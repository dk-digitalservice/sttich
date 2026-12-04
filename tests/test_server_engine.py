# why: AE-4, AE-5, SA-8
"""Tests for the engine switch in sttich/server.py
(docs/architecture/asr-engine.md, docs/architecture/server-api.md).

Three invariants, three halves:

AE-5 -- THE SWITCH. Without ``--engine`` the engine is faster-whisper. With
  ``faster-whisper`` exactly ``loader(compute_type=…, num_threads=…,
  device=…)`` is called and the Parakeet loader never; with ``parakeet``
  exactly once ``recognizer_loader(paths, num_threads=…)`` and the
  faster-whisper loader never. ``parakeet`` with ``device=cuda`` or
  ``compute_type != int8`` ends in an error, BEFORE any loader is called --
  and before the assembly reaches for the network or the cache. A value
  outside the set ends with code 2.

AE-4 -- THE STEP IN THE SERVER. With ``parakeet`` every file dictation and
  every block of the stream goes through the ONE recognizer instance built at
  start in a SINGLE decode call over the whole array, every meeting in
  windows of ``FW_WINDOW_SECONDS``; each decode call is exactly one queue
  entry, dictation priority for file and block, meeting priority per window.
  Neither ``device`` nor ``compute_type`` nor ``language`` reaches the loader
  or the decode call. No warmup. The module side of the step is in
  tests/test_transcribe_parakeet.py.

SA-8 -- THE INTERFACE. ``GET /health`` answers 200 for EVERY start
  configuration with exactly the five fields from SA-3; ``model`` names the
  model of the chosen engine and ``device`` is ``cpu`` for Parakeet.
  Everything else is the same with both engines: for the same segment list
  ``POST /v1/audio/transcriptions`` and ``POST /v1/audio/stream`` give the
  same status code, the same media type and the same body -- including the
  mirrored ``language`` field in ``verbose_json``.

Oracles in detail:
- State predicate: the log records of two loader fakes (who with which
  arguments), a recognizer fake with EXACTLY the four points from
  asr-engine.md and a queue fake (priorities).
- Reference implementation for the meeting windows: ``transcribe._fw_windows``
  (named as the reference); for the blocks of the stream a fresh
  ``stream.Chunker`` with the same VAD fake.
- Differential: engine without switch against ``--engine faster-whisper``
  (same loader AND decode log records) and two engines delivering the same
  segments through the same app (responses compared).

No network, no model cache, no model, no real VAD, no thread: the seams are
loader, recognizer loader, model paths, VAD factory and the queue. So that a
reach into the model cache is noticed, ``server.models`` stands during the
start on a value that throws on EVERY access. Requests go through the
FastAPI ``TestClient`` in-process, never against port 9001
(docs/architecture/testing.md, "Test Hygiene").

Umlauts are written as ae/oe/ue as in the rest of the test suite, also in
the literally adopted examples.
"""

import contextlib
import inspect
import io
import sys
from collections import namedtuple
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from sttich import audio, models, server, stream
from sttich import transcribe as T

SR = audio.TARGET_SAMPLE_RATE
DEVICES = ("auto", "cuda", "cpu")
PARAKEET_DEVICES = ("auto", "cpu")
COMPUTE_TYPES = ("int8", "float32", "float16", "int8_float16")
LANGUAGES = ("de", "en", "fr", "nl", "zh")
FORMATS = ("json", "text", "verbose_json")
HEALTH_FIELDS = {"status", "model", "device", "gpu_queue", "jobs_active"}
VERBOSE_FIELDS = {"task", "language", "duration", "text", "segments",
                  "processing_seconds"}

PATHS = models.ModelPaths(
    vad="vad-fake.onnx", embedding="emb-fake.onnx",
    encoder="encoder-fake.onnx", decoder="decoder-fake.onnx",
    joiner="joiner-fake.onnx", tokens="tokens-fake.txt")


# --- Toolkit ----------------------------------------------------------------

@contextlib.contextmanager
def _patched(obj, name, value):
    """``setattr`` with rollback.

    Not pytest's ``monkeypatch``: that is function-scoped and does not play
    well with ``@given`` (HealthCheck.function_scoped_fixture).
    """
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def _module(name, value):
    """Hangs a module into ``sys.modules`` and takes it out again."""
    old = sys.modules.get(name)
    sys.modules[name] = value
    try:
        yield
    finally:
        if old is None:
            del sys.modules[name]
        else:
            sys.modules[name] = old


def _without(body, *fields):
    return {k: v for k, v in body.items() if k not in fields}


class _Forbidden:
    """Every attribute access is an error.

    This makes it noticeable if the start, with passed paths, reaches into the
    network or the model cache -- and, in the three failed starts, that it
    DOES, before it rejects.
    """

    def __init__(self, what):
        self._what = what

    def __getattr__(self, name):
        raise AssertionError(
            f"the start touched {self._what}.{name}; with passed paths it "
            "may neither reach the network nor the cache, and a rejected "
            "start not at all")


class _ModelsFake:
    """Fake of the assembly module: logs ``download``/``resolve_paths``."""

    def __init__(self, paths):
        self._paths = paths
        self.download_calls = []
        self.resolve_calls = []
        self.ModelPaths = models.ModelPaths

    def download(self, engines):
        self.download_calls.append(list(engines))

    def resolve_paths(self, engine=None):
        self.resolve_calls.append(engine)
        return self._paths


# --- The fakes of the faster-whisper side ----------------------------------

_Call = namedtuple("_Call", "samples kwargs")


class _Pipeline:
    """Fake of the faster-whisper pipeline: exactly the two points the server
    uses -- ``transcribe`` and the chain ``model.model.device``."""

    def __init__(self, device, fw_segments=()):
        self.model = SimpleNamespace(model=SimpleNamespace(device=device))
        self.calls = []
        self._fw_segments = list(fw_segments)

    def transcribe(self, samples, **kw):
        assert isinstance(samples, np.ndarray), type(samples)
        assert samples.dtype == np.float32, samples.dtype
        self.calls.append(_Call(samples, dict(kw)))
        return iter(self._fw_segments), None


class _Loader:
    """Fake of the faster-whisper loader: holds on to WHAT reached it."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.calls = []

    def __call__(self, *args, **kw):
        self.calls.append((args, dict(kw)))
        return self.pipeline


# --- The fakes of the Parakeet side ----------------------------------------

# ONE decode result for all blocks: the gap 0.5 -> 2.0 lies above
# GAP_THRESHOLD_SECONDS and splits into two segments. The same numbers lie
# below as faster-whisper words -- so both engines deliver segment for
# segment the same, and the differential comparison of SA-8 has something
# to compare that is not empty.
_TOKENS = (" Hallo", " Welt", " und", " Tschuess")
_TIMES = (0.0, 0.5, 2.0, 2.5)
_DURATIONS = (0.25, 0.25, 0.25, 0.25)

_FW_SEGMENTS = (SimpleNamespace(
    start=0.0, end=2.75, text="Hallo Welt und Tschuess",
    words=[SimpleNamespace(word=t, start=z, end=z + d)
           for t, z, d in zip(_TOKENS, _TIMES, _DURATIONS)]),)

_Decode = namedtuple("_Decode", "sample_rate samples")


class _Result:
    """Exactly the points that asr-engine.md names on the sherpa result."""

    def __init__(self):
        self.text = "".join(_TOKENS).strip()
        self.tokens = list(_TOKENS)
        self.timestamps = list(_TIMES)
        self.durations = list(_DURATIONS)


class _Stream:
    """Fake of the sherpa stream: ``accept_waveform`` and ``result``."""

    def __init__(self):
        self.sample_rate = None
        self.fed = None
        self.done = False

    def accept_waveform(self, sample_rate, samples):
        assert self.fed is None, "accept_waveform twice on one stream"
        assert isinstance(sample_rate, int), type(sample_rate)
        assert isinstance(samples, np.ndarray), type(samples)
        assert samples.dtype == np.float32, samples.dtype
        self.sample_rate = sample_rate
        self.fed = np.array(samples, copy=True)

    @property
    def result(self):
        assert self.done, "result read before decode_stream has run"
        return _Result()


class _Recognizer:
    """Fake of the sherpa recognizer: EXACTLY the four points of the domain.

    No ``model``, no ``device``, no ``transcribe`` -- whoever touches more
    here is noticed. Logs every decode call.
    """

    def __init__(self):
        self.calls = []
        self.streams = []

    def create_stream(self):
        stream = _Stream()
        self.streams.append(stream)
        return stream

    def decode_stream(self, stream):
        assert any(s is stream for s in self.streams), "foreign stream"
        assert stream.fed is not None, "decode_stream without accept_waveform"
        assert not stream.done, "decode_stream twice on one stream"
        self.calls.append(_Decode(stream.sample_rate, stream.fed))
        stream.done = True


class _RecognizerLoader:
    """Fake of the Parakeet loader: holds on to WHAT reached it."""

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.calls = []

    def __call__(self, *args, **kw):
        self.calls.append((args, dict(kw)))
        return self.recognizer


# --- VAD and queue ---------------------------------------------------------

_Speech = namedtuple("_Speech", "start samples")


class _Vad:
    """Fake of the sherpa Silero VAD: exactly the five points of the chunker."""

    def __init__(self, window_size=512, regions=(), lag=0):
        self.config = SimpleNamespace(
            silero_vad=SimpleNamespace(window_size=int(window_size)))
        self.fed = 0
        self._regions = [(int(a), int(b)) for a, b in regions]
        self._lag = int(lag)
        self._next = 0
        self._reported = []

    def accept_waveform(self, samples):
        window = self.config.silero_vad.window_size
        assert len(samples) == window, f"VAD gets {len(samples)} instead of {window}"
        assert samples.dtype == np.float32, samples.dtype
        self.fed += window
        while self._next < len(self._regions):
            start, end = self._regions[self._next]
            if end + self._lag > self.fed:
                break
            self._reported.append(
                _Speech(start, np.zeros(end - start, dtype=np.float32)))
            self._next += 1

    def empty(self):
        return not self._reported

    @property
    def front(self):
        return self._reported[0]

    def pop(self):
        self._reported.pop(0)


class _VadFactory:
    """Fake of the VAD factory: one own VAD per session, with log records."""

    def __init__(self, window_size=512, regions=(), lag=0):
        self.calls = []
        self.built = []
        self._kind = (window_size, tuple(regions), lag)

    def __call__(self, path, threads):
        self.calls.append((path, threads))
        window, regions, lag = self._kind
        vad = _Vad(window, regions, lag)
        self.built.append(vad)
        return vad


class _Gpu:
    """Fake of the queue: computes every step immediately in the caller.

    No thread -- a property test builds hundreds of engines, and the order of
    the decode calls is then that of the code. Logs the priorities.
    """

    def __init__(self, pending=0):
        self.priorities = []
        self._pending = int(pending)

    def submit(self, priority, fn):
        self.priorities.append(priority)
        fut = Future()
        try:
            fut.set_result(fn())
        except BaseException as exc:      # like GpuQueue: forward to the caller
            fut.set_exception(exc)
        return fut

    def pending(self):
        return self._pending


# --- The start -------------------------------------------------------------

_Start = namedtuple("_Start", "engine device compute_type threads resolved")
_Setup = namedtuple(
    "_Setup",
    "engine pipeline loader recognizer recognizer_loader factory gpu paths warmup")

fw_starts = st.builds(
    _Start, engine=st.just("faster-whisper"), device=st.sampled_from(DEVICES),
    compute_type=st.sampled_from(COMPUTE_TYPES), threads=st.integers(1, 32),
    resolved=st.sampled_from(("cpu", "cuda", "cuda:0")))
pk_starts = st.builds(
    _Start, engine=st.just("parakeet"), device=st.sampled_from(PARAKEET_DEVICES),
    compute_type=st.just("int8"), threads=st.integers(1, 32),
    resolved=st.just("cpu"))
starts = fw_starts | pk_starts


@contextlib.contextmanager
def _engine(start, *, window_size=512, regions=(), lag=0, pending=0,
            engine_set=True):
    """A REAL ``Engine`` over its seams: no network, no cache, no model, no
    real VAD, no thread.

    ``engine_set=False`` leaves the switch AWAY -- that is the default
    start.
    """
    pipeline = _Pipeline(start.resolved, _FW_SEGMENTS)
    loader = _Loader(pipeline)
    recognizer = _Recognizer()
    recognizer_loader = _RecognizerLoader(recognizer)
    factory = _VadFactory(window_size, regions, lag)
    gpu = _Gpu(pending)
    extra = {"engine": start.engine} if engine_set else {}
    with _patched(server, "GpuQueue", lambda: gpu), \
            _patched(server, "models", _Forbidden("models")):
        engine = server.Engine(start.compute_type, start.threads, start.device,
                               loader=loader, recognizer_loader=recognizer_loader,
                               paths=PATHS, vad_factory=factory, **extra)
        yield _Setup(engine, pipeline, loader, recognizer, recognizer_loader,
                     factory, gpu, PATHS, len(pipeline.calls))


def _failed_start(engine, compute_type, threads, device, *, paths=None):
    """A start that MUST end in ValueError -- and returns the two loader
    fakes, so the caller can prove that neither was called.

    ``server.models`` throws here on every access: if the assembly reaches in
    before it is rejected, an AssertionError comes out instead of the
    ValueError and the test fails.
    """
    loader = _Loader(_Pipeline("cuda", _FW_SEGMENTS))
    recognizer_loader = _RecognizerLoader(_Recognizer())
    factory = _VadFactory()
    gpu = _Gpu()
    with _patched(server, "GpuQueue", lambda: gpu), \
            _patched(server, "models", _Forbidden("models")):
        with pytest.raises(ValueError):
            server.Engine(compute_type, threads, device, engine=engine,
                          loader=loader, recognizer_loader=recognizer_loader,
                          paths=paths, vad_factory=factory)
    return loader, recognizer_loader


# --- Audio -----------------------------------------------------------------

def _segments(length, seed):
    """Speech segments of a recording: disjoint, sorted, deterministic."""
    rng = np.random.default_rng(seed)
    count = int(rng.integers(0, 6))
    bounds = sorted(int(x) for x in rng.integers(0, max(int(length), 1), 2 * count))
    segments = []
    for lo, hi in zip(bounds[::2], bounds[1::2]):
        if hi > lo and (not segments or lo > segments[-1][1]):
            segments.append((lo, hi))
    return segments


def _recording(length, seed):
    """Recording of speech and silence, float32, deterministic from ``seed``."""
    rng = np.random.default_rng(seed + 1)
    samples = np.zeros(int(length), dtype=np.float32)
    for lo, hi in _segments(length, seed):
        samples[lo:hi] = (rng.standard_normal(hi - lo) * 0.3).astype(np.float32)
    return samples


def _pcm(length, seed):
    """The same recording as PCM s16le and as float32, bit-equal converted."""
    rng = np.random.default_rng(seed + 2)
    values = np.zeros(int(length), dtype="<i2")
    segments = _segments(length, seed)
    for lo, hi in segments:
        values[lo:hi] = rng.integers(-9000, 9000, hi - lo).astype("<i2")
    floats = values.astype(np.float32) / stream.PCM_FULL_SCALE
    return values.tobytes(), floats, segments


def _chunk(data, sizes):
    """Splits the body into chunks of the given sizes (rest as the last)."""
    chunks = []
    pos = 0
    for size in sizes:
        if pos >= len(data):
            break
        chunks.append(data[pos:pos + max(1, size)])
        pos += max(1, size)
    if pos < len(data):
        chunks.append(data[pos:])
    return chunks


def _log_records(recognizer):
    """The decode log records of the Parakeet side."""
    return [(a.sample_rate, a.samples) for a in recognizer.calls]


def _same_log_records(left, right):
    if len(left) != len(right):
        return False
    return all(a == b and np.array_equal(s_l, s_r)
               for (a, s_l), (b, s_r) in zip(left, right))


def _fw_log_records(pipeline):
    return [(a.samples, sorted((k, repr(v)) for k, v in a.kwargs.items()))
            for a in pipeline.calls]


def _same_fw_log_records(left, right):
    if len(left) != len(right):
        return False
    return all(kw_l == kw_r and np.array_equal(s_l, s_r)
               for (s_l, kw_l), (s_r, kw_r) in zip(left, right))


# --- AE-5: which loader, with which arguments ------------------------------

@given(start=starts)
@example(start=_Start("faster-whisper", "auto", "int8", 4, "cuda"))
@example(start=_Start("parakeet", "cpu", "int8", 4, "cpu"))
def test_exactly_one_loader_per_engine_and_never_the_other(start):
    """AE-5, core: with ``faster-whisper`` exactly
    ``loader(compute_type=…, num_threads=…, device=…)`` and never the
    Parakeet loader; with ``parakeet`` exactly once
    ``recognizer_loader(paths, num_threads=…)`` -- paths POSITIONAL,
    ``num_threads`` as keyword, and NOTHING else -- and never the
    faster-whisper loader."""
    with _engine(start) as setup:
        assert setup.engine.engine == start.engine
        assert setup.engine.threads == start.threads
        assert setup.engine.paths is setup.paths
        assert setup.engine.jobs == {}
        assert setup.factory.calls == []       # the VAD is created per session
        if start.engine == "faster-whisper":
            assert len(setup.loader.calls) == 1, setup.loader.calls
            args, kwargs = setup.loader.calls[0]
            assert args == (), args
            assert kwargs == {"compute_type": start.compute_type,
                              "num_threads": start.threads,
                              "device": start.device}
            assert setup.recognizer_loader.calls == [], setup.recognizer_loader.calls
            assert setup.engine.pipeline is setup.pipeline
            assert setup.engine.model == T.FW_MODEL
            assert setup.engine.device == start.resolved
            assert setup.engine.device == setup.pipeline.model.model.device
        else:
            assert len(setup.recognizer_loader.calls) == 1, \
                setup.recognizer_loader.calls
            args, kwargs = setup.recognizer_loader.calls[0]
            assert args == (setup.paths,), args
            assert kwargs == {"num_threads": start.threads}, kwargs
            assert setup.loader.calls == [], setup.loader.calls
            assert setup.engine.pipeline is setup.recognizer
            assert setup.engine.model == T.PARAKEET_MODEL
            assert setup.engine.device == "cpu"


@given(start=pk_starts)
@example(start=_Start("parakeet", "auto", "int8", 4, "cpu"))
@example(start=_Start("parakeet", "cpu", "int8", 4, "cpu"))
def test_for_parakeet_auto_and_cpu_both_mean_cpu(start):
    """"``auto`` and ``cpu`` both mean cpu for Parakeet -- there is nothing
    else that ``auto`` could silently load."

    ``/health.device`` is the CONSTANT ``cpu``, not read from a library
    chain: the recognizer fake has none, and a reach for it fails here.
    """
    with _engine(start) as setup:
        assert setup.engine.device == "cpu"
        assert start.device in PARAKEET_DEVICES
        # The device does NOT reach the loader -- it sees only the paths and
        # the thread count.
        args, kwargs = setup.recognizer_loader.calls[0]
        assert args == (setup.paths,), args
        assert kwargs == {"num_threads": start.threads}, kwargs


@given(compute_type=st.sampled_from(COMPUTE_TYPES), threads=st.integers(1, 32))
def test_parakeet_on_cuda_fails_before_any_loader(compute_type, threads):
    """"``--engine parakeet --device cuda`` ends in an error at start,
    BEFORE any loader is called." And before the assembly reaches for the
    network."""
    loader, recognizer_loader = _failed_start(
        "parakeet", compute_type, threads, "cuda")
    assert loader.calls == [], loader.calls
    assert recognizer_loader.calls == [], recognizer_loader.calls


@given(compute_type=st.sampled_from(COMPUTE_TYPES[1:]),
       device=st.sampled_from(PARAKEET_DEVICES), threads=st.integers(1, 32))
@example(compute_type="float32", device="auto", threads=4)
def test_parakeet_with_other_compute_type_fails_before_any_loader(compute_type,
                                                                  device, threads):
    """"``--compute-type`` not equal to ``int8`` together with ``--engine
    parakeet`` likewise ends in an error at start: the int8 is in the
    weights, and a start switch without effect should not silently pass." """
    assert compute_type != "int8"
    loader, recognizer_loader = _failed_start(
        "parakeet", compute_type, threads, device)
    assert loader.calls == [], loader.calls
    assert recognizer_loader.calls == [], recognizer_loader.calls


@given(value=st.text(max_size=12).filter(lambda s: s not in ("faster-whisper",
                                                             "parakeet")),
       device=st.sampled_from(DEVICES), compute_type=st.sampled_from(COMPUTE_TYPES),
       threads=st.integers(1, 32))
def test_an_unknown_engine_value_fails_before_any_loader(value, device,
                                                         compute_type, threads):
    """"engine outside of ENGINES -> ValueError", and no loader is called.
    At the parser the same typo ends with code 2 (below); the engine itself
    lets it through no less."""
    loader, recognizer_loader = _failed_start(
        value, compute_type, threads, device)
    assert loader.calls == [], loader.calls
    assert recognizer_loader.calls == [], recognizer_loader.calls


@given(start=fw_starts, duration=st.integers(2, 2600), seed=st.integers(0, 2 ** 24),
       language=st.sampled_from(LANGUAGES))
@example(start=_Start("faster-whisper", "auto", "int8", 8, "cuda"), duration=1200,
         seed=3, language="de")
def test_without_engine_flag_matches_faster_whisper(start, duration, seed,
                                                    language):
    """The differential half of AE-5: the engine WITHOUT the ``engine``
    argument and the engine with ``engine="faster-whisper"`` produce the same
    loader log records AND call for call the same decode log records,
    including the warmup. The Parakeet loader is never called in both. This
    is the proof that the default start is unchanged."""
    samples = _recording(duration * SR // 10, seed)
    log_records, loader_arguments = [], []
    for patched in (False, True):
        with _engine(start, engine_set=patched) as setup:
            setup.engine.dictate(samples, language)
            setup.engine.transcribe_meeting(samples, language=language)
            log_records.append(_fw_log_records(setup.pipeline))
            loader_arguments.append(setup.loader.calls)
            assert setup.recognizer_loader.calls == []
            assert setup.recognizer.calls == []
            assert setup.engine.engine == "faster-whisper"
            assert setup.engine.model == T.FW_MODEL
    assert _same_fw_log_records(log_records[0], log_records[1])
    assert loader_arguments[0] == loader_arguments[1]


@given(start=starts)
def test_no_loader_is_called_twice_and_the_other_engine_stays_cold(start):
    """A model is loaded ONCE and reused (asr-engine.md): also across
    dictation, meeting and stream it stays at one loader call, and the other
    engine is never touched."""
    samples = _recording(40 * SR, 5)
    with _engine(start) as setup:
        setup.engine.dictate(samples, "de")
        setup.engine.transcribe_meeting(samples, language="de")
        setup.engine.new_stream_session("de")
        assert len(setup.loader.calls) + len(setup.recognizer_loader.calls) == 1
        if start.engine == "parakeet":
            assert setup.pipeline.calls == [], setup.pipeline.calls
        else:
            assert setup.recognizer.calls == [], setup.recognizer.calls


# --- AE-4: the step in the server ------------------------------------------

@given(start=pk_starts, language=st.sampled_from(LANGUAGES),
       duration=st.integers(2, 3400), seed=st.integers(0, 2 ** 24))
@example(start=_Start("parakeet", "cpu", "int8", 4, "cpu"), language="de",
         duration=3000, seed=3)
@example(start=_Start("parakeet", "cpu", "int8", 4, "cpu"), language="de",
         duration=1201, seed=3)
def test_parakeet_dictation_one_pass_meeting_one_window_per_call(
        start, language, duration, seed):
    """AE-4 at the server: a dictation is exactly ONE decode call over the
    whole audio with dictation priority; a meeting in windows of
    ``FW_WINDOW_SECONDS`` of each with meeting priority, and the windows tile
    the audio without gaps. Each decode call is exactly ONE entry of the
    queue, and all run on THE SAME recognizer instance."""
    samples = _recording(duration * SR // 10, seed)
    windows = T._fw_windows(samples)
    with _engine(start) as setup:
        assert setup.recognizer.calls == [], "Parakeet has no warmup"
        assert setup.gpu.priorities == [], setup.gpu.priorities
        assert setup.engine.pipeline is setup.recognizer

        setup.engine.dictate(samples, language)
        dictation = list(setup.recognizer.calls)
        assert len(dictation) == 1, len(dictation)
        assert np.array_equal(dictation[0].samples, samples)
        assert dictation[0].sample_rate == SR
        assert setup.gpu.priorities == [server.PRIO_DICTATION]

        setup.recognizer.calls.clear()
        setup.gpu.priorities.clear()
        progress = []
        setup.engine.transcribe_meeting(samples, language=language,
                                        on_block=lambda d, g: progress.append((d, g)))
        meeting = list(setup.recognizer.calls)
        assert len(meeting) == len(windows), (len(meeting), len(windows))
        assert [len(a.samples) for a in meeting] == [hi - lo for lo, hi in windows]
        assert np.array_equal(np.concatenate([a.samples for a in meeting]), samples)
        assert max(len(a.samples) for a in meeting) <= T.FW_WINDOW_SECONDS * SR
        assert setup.gpu.priorities == [server.PRIO_MEETING] * len(windows)
        assert progress[0] == (0, len(windows))
        assert progress[-1] == (len(windows), len(windows))
        assert setup.pipeline.calls == [], "the faster-whisper side stayed cold"

    if len(samples) <= T.FW_WINDOW_SECONDS * SR:
        assert len(windows) == 1, windows
    else:
        assert len(windows) >= 2, windows


@given(start=pk_starts, language=st.sampled_from(LANGUAGES),
       duration=st.integers(200, 700), seed=st.integers(0, 2 ** 24),
       sizes=st.lists(st.integers(1, 400000), min_size=1, max_size=8),
       window_size=st.sampled_from((256, 512, 1024)), lag=st.integers(0, 4096),
       sessions=st.integers(1, 3))
def test_parakeet_every_stream_block_is_one_pass(start, language, duration,
                                                 seed, sizes,
                                                 window_size, lag,
                                                 sessions):
    """Every block of the stream goes through the same recognizer in ONE
    decode call, with dictation priority and one queue entry per block.

    Reference for the blocks: a fresh ``stream.Chunker`` with the same VAD
    fake. Too-short blocks (under 0.1 s) are not decoded by the step, but
    the stream does insert them; the reference separates that -- the same
    threshold as with faster-whisper.

    Each session gets its OWN VAD from the factory.
    """
    raw, floats, segments = _pcm(duration * SR // 10, seed)

    reference = stream.Chunker(_Vad(window_size, segments, lag))
    blocks = reference.feed(floats) + reference.finish()
    decoded = [b for b in blocks if len(b.samples) >= SR // 10]

    with _engine(start, window_size=window_size, regions=segments,
                 lag=lag) as setup:
        open_sessions = [setup.engine.new_stream_session(language)
                         for _ in range(sessions)]
        assert setup.factory.calls == [(setup.paths.vad, start.threads)] * sessions
        assert len({id(v) for v in setup.factory.built}) == sessions

        for piece in _chunk(raw, sizes):
            open_sessions[0].feed(piece)
        open_sessions[0].finish()

        calls = list(setup.recognizer.calls)
        assert len(calls) == len(decoded), (len(calls), len(decoded))
        for call, block in zip(calls, decoded):
            assert np.array_equal(call.samples, block.samples)
            assert call.sample_rate == SR
        assert setup.gpu.priorities == [server.PRIO_DICTATION] * len(blocks)
        assert setup.pipeline.calls == [], "the faster-whisper side stayed cold"


@given(several=st.lists(pk_starts, min_size=2, max_size=3),
       languages=st.lists(st.sampled_from(LANGUAGES), min_size=2, max_size=3),
       duration=st.integers(2, 2600), seed=st.integers(0, 2 ** 24))
@example(several=[_Start("parakeet", "auto", "int8", 4, "cpu"),
                  _Start("parakeet", "cpu", "int8", 8, "cpu")],
         languages=["de", "en"], duration=1500, seed=7)
def test_parakeet_decode_log_depends_on_neither_configuration_nor_language(
        several, languages, duration, seed):
    """The differential half of AE-4: two configurations and two languages
    produce call for call the same decode log records.

    Neither ``device`` nor ``compute_type`` nor ``language`` reaches the
    recognizer; only ``num_threads`` reaches the loader, and the loader is
    the counter-check here: it differs, the log records do not.
    """
    samples = _recording(duration * SR // 10, seed)
    log_records, loader_arguments = [], []
    for nr, start in enumerate(several):
        language = languages[nr % len(languages)]
        with _engine(start) as setup:
            setup.engine.dictate(samples, language)
            setup.engine.transcribe_meeting(samples, language=language)
            log_records.append(_log_records(setup.recognizer))
            args, kwargs = setup.recognizer_loader.calls[0]
            loader_arguments.append(kwargs["num_threads"])
            assert set(kwargs) == {"num_threads"}, kwargs
            assert args == (setup.paths,), args
    for records in log_records[1:]:
        assert _same_log_records(records, log_records[0])
    if len({s.threads for s in several}) > 1:
        assert len(set(loader_arguments)) > 1


@given(start=starts)
def test_the_bound_step_belongs_to_the_chosen_engine(start):
    """"The engine choice reaches exactly two places: WHICH LOADER [...] and
    WHICH step is bound in ``dictate``, ``transcribe_meeting`` and
    ``_block_submitter(transcribe_fn=…)``."

    The step is checked by its EFFECT, not by its identity: it takes the
    keywords of the step contract and decodes over the object that comes in
    as ``pipeline`` -- only so is it usable as ``transcribe_fn`` of
    ``_block_submitter``.
    """
    samples = _recording(20 * SR, 3)
    pipeline = _Pipeline("cpu", _FW_SEGMENTS)
    recognizer = _Recognizer()
    with _engine(start) as setup:
        step = setup.engine.transcribe_fn
        assert callable(step)
        step(samples, PATHS, language="de", num_threads=4, window_seconds=None,
             pipeline=pipeline if start.engine == "faster-whisper" else recognizer)
    if start.engine == "faster-whisper":
        assert len(pipeline.calls) == 1, pipeline.calls
        assert recognizer.calls == [], recognizer.calls
    else:
        assert len(recognizer.calls) == 1, recognizer.calls
        assert pipeline.calls == [], pipeline.calls


# --- Contract: the assembly -------------------------------------------------

@given(start=starts)
def test_contract_passed_paths_switch_off_the_assembly_completely(start):
    """"paths is not None -> models.download()/models.resolve_paths() are NOT
    called (no network, no cache, no model)."

    Proven by the fact that ``server.models`` stands for the whole start on a
    value that throws on EVERY access.
    """
    with _engine(start) as setup:
        assert setup.engine.paths is PATHS


@given(start=starts)
def test_contract_without_paths_each_engine_fetches_its_own_models(start):
    """Without ``paths`` the start assembles over ``models``: faster-whisper
    with ``download([])`` and ``resolve_paths(engine="faster-whisper")``,
    Parakeet with ``download(["parakeet"])`` and
    ``resolve_paths(engine="parakeet")``."""
    fake = _ModelsFake(PATHS)
    pipeline = _Pipeline(start.resolved, _FW_SEGMENTS)
    loader = _Loader(pipeline)
    recognizer_loader = _RecognizerLoader(_Recognizer())
    with _patched(server, "GpuQueue", _Gpu), \
            _patched(server, "models", fake):
        engine = server.Engine(start.compute_type, start.threads, start.device,
                               engine=start.engine, loader=loader,
                               recognizer_loader=recognizer_loader,
                               vad_factory=_VadFactory())
    expected = [] if start.engine == "faster-whisper" else ["parakeet"]
    assert fake.download_calls == [expected], fake.download_calls
    assert fake.resolve_calls == [start.engine], fake.resolve_calls
    assert engine.paths is PATHS


def test_contract_the_engine_signature_stays_positionally_identical():
    """"The three POSITIONAL parameters stay positionally identical; engine
    is keyword-only with default faster-whisper." AE-1 and SA-1..SA-3 call
    ``Engine(compute_type, threads, device, …)`` exactly so -- they must stay
    green byte for byte."""
    parameter = inspect.signature(server.Engine.__init__).parameters
    assert list(parameter)[:4] == ["self", "compute_type", "threads", "device"]
    for name, default in (("compute_type", "int8"), ("threads", 4),
                          ("device", "auto")):
        assert parameter[name].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert parameter[name].default == default
    for name in ("engine", "loader", "recognizer_loader", "moonshine_loader",
                 "paths", "vad_factory"):
        assert parameter[name].kind is inspect.Parameter.KEYWORD_ONLY, name
    assert parameter["engine"].default == "faster-whisper"
    assert parameter["recognizer_loader"].default is T._build_recognizer
    assert parameter["loader"].default is T.load_faster_whisper
    # (changed 2026-10-07: third engine moonshine, asr-engine.md "Third Engine")
    assert parameter["moonshine_loader"].default is T._build_moonshine
    assert server.ENGINES == ("faster-whisper", "parakeet", "moonshine")
    assert (server.PRIO_DICTATION, server.PRIO_MEETING) == (0, 1)
    assert T.PARAKEET_MODEL == "parakeet-tdt-0.6b-v3-int8"


def test_contract_block_submitter_takes_the_step_as_parameter():
    """"``_block_submitter(gpu, paths, pipeline, *, language, num_threads,
    transcribe_fn=transcribe.transcribe_faster_whisper)`` -- unchanged (seam):
    ONE entry, PRIO_DICTATION, window_seconds=None." """
    parameter = inspect.signature(server._block_submitter).parameters
    assert list(parameter) == ["gpu", "paths", "pipeline", "language",
                               "num_threads", "transcribe_fn"]
    assert parameter["transcribe_fn"].default is T.transcribe_faster_whisper

    recognizer = _Recognizer()
    gpu = _Gpu()
    samples = _recording(20 * SR, 2)
    seen = []

    def _step(samples_, paths_, **kw):
        seen.append((samples_, paths_, kw))
        return []

    submit = server._block_submitter(gpu, PATHS, recognizer, language="de",
                                     num_threads=4, transcribe_fn=_step)
    submit(samples).result()
    assert gpu.priorities == [server.PRIO_DICTATION]
    assert len(seen) == 1
    samples_, paths_, kw = seen[0]
    assert np.array_equal(samples_, samples)
    assert paths_ is PATHS
    assert kw["pipeline"] is recognizer
    assert kw["window_seconds"] is None
    assert kw["language"] == "de"

    # And with the REAL Parakeet step on it: one block, one pass, one entry
    # with dictation priority (AE-4).
    gpu = _Gpu()
    submit = server._block_submitter(gpu, PATHS, recognizer, language="de",
                                     num_threads=4,
                                     transcribe_fn=T.transcribe_parakeet)
    submit(samples).result()
    assert gpu.priorities == [server.PRIO_DICTATION]
    assert len(recognizer.calls) == 1, recognizer.calls
    assert np.array_equal(recognizer.calls[0].samples, samples)


def test_contract_create_app_knows_no_engine():
    """"``create_app`` knows NO engine: no branch, no engine name, no model
    constant in the source of create_app (server-api.md)." """
    source = inspect.getsource(server.create_app)
    for word in ("parakeet", "Parakeet", "faster-whisper", "faster_whisper",
                 "FW_MODEL", "PARAKEET_MODEL", "large-v3-turbo", "ENGINES"):
        assert word not in source, word


# --- SA-8: /health and the interface ----------------------------------------

class _Switch:
    """A pointer to the engine of the example.

    ``create_app`` binds the engine once; so that not every example builds
    its own app and its own TestClient (measured: the build costs more than
    the request), the app sees this switch and every example sets it.
    """

    def __init__(self):
        self.target = None

    def __getattr__(self, name):
        return getattr(self.target, name)


_SWITCH = _Switch()
_BUILT = []


def _client(engine):
    """TestClient over ``create_app`` -- in-process, fake instead of model,
    never against port 9001 (testing.md)."""
    _SWITCH.target = engine       # first: ``create_app`` may read the engine
    if not _BUILT:
        from fastapi.testclient import TestClient
        _BUILT.append(TestClient(server.create_app(_SWITCH)))
    return _BUILT[0]


@given(start=starts, pending=st.integers(0, 50),
       states=st.lists(st.sampled_from(("queued", "running", "done", "error")),
                       max_size=6))
@example(start=_Start("parakeet", "cpu", "int8", 4, "cpu"), pending=0, states=[])
@example(start=_Start("faster-whisper", "auto", "int8", 8, "cuda"), pending=0,
         states=[])
def test_health_names_the_model_of_the_chosen_engine(start, pending, states):
    """SA-8: 200 for EVERY start configuration with exactly the five fields
    from SA-3; ``model`` names the model of the chosen engine, and for
    Parakeet ``device`` is the constant ``cpu``."""
    with _engine(start, pending=pending) as setup:
        for nr, status in enumerate(states):
            setup.engine.jobs[f"j{nr}"] = server.Job(
                id=f"j{nr}", filename="a.m4a", speakers=None,
                meeting_date="2026-09-28", prefix="", language="de", status=status)
        response = _client(setup.engine).get("/health")
        body = response.json()
        assert response.status_code == 200
        assert set(body) == HEALTH_FIELDS, body
        assert body["status"] == "ok"
        assert body["gpu_queue"] == pending
        assert body["jobs_active"] == sum(1 for s in states
                                          if s in ("queued", "running"))
        if start.engine == "faster-whisper":
            assert body["model"] == T.FW_MODEL
            assert body["device"] == start.resolved
        else:
            assert body["model"] == T.PARAKEET_MODEL
            assert body["model"] == "parakeet-tdt-0.6b-v3-int8"
            assert body["device"] == "cpu"


@given(fmt=st.sampled_from(FORMATS), language=st.sampled_from(LANGUAGES),
       seconds=st.integers(1, 40), device=st.sampled_from(DEVICES),
       threads=st.integers(1, 32))
@example(fmt="verbose_json", language="de", seconds=30, device="auto", threads=4)
@example(fmt="verbose_json", language="en", seconds=5, device="cpu", threads=8)
def test_both_engines_answer_identically_on_both_dictation_paths(fmt, language,
                                                                 seconds, device,
                                                                 threads):
    """The differential half of SA-8: two engines differing ONLY in the
    engine choice and delivering the same segments, through the same app --
    same status code, same media type, same body (except
    ``processing_seconds``), on ``/v1/audio/transcriptions`` as on
    ``/v1/audio/stream``. ``language`` is mirrored also for Parakeet,
    although it effects nothing there.

    Requested with a REAL engine, a real session and a real chunker; only
    the model, recognizer, VAD and queue are fakes.
    """
    samples = seconds * SR
    body = bytes(2 * samples)
    files, streams, healths = [], [], []
    for start in (_Start("faster-whisper", device, "int8", threads, "cuda"),
                  _Start("parakeet", "cpu", "int8", threads, "cpu")):
        with _engine(start) as setup:
            client = _client(setup.engine)
            with _patched(server.audio, "decode",
                          lambda path: np.zeros(samples, dtype=np.float32)):
                files.append(client.post(
                    "/v1/audio/transcriptions",
                    files={"file": ("a.wav", b"fake")},
                    data={"language": language, "response_format": fmt}))
            streams.append(client.post("/v1/audio/stream", content=body,
                                       params={"language": language,
                                               "response_format": fmt}))
            healths.append(client.get("/health").json())

    for responses in (files, streams):
        assert [a.status_code for a in responses] == [200, 200], \
            [a.text for a in responses]
        assert responses[0].headers["content-type"] == \
            responses[1].headers["content-type"]
        if fmt == "verbose_json":
            left, right = (a.json() for a in responses)
            assert set(left) == VERBOSE_FIELDS, left
            assert left["language"] == language
            assert right["language"] == language
            assert _without(left, "processing_seconds") == \
                _without(right, "processing_seconds")
        else:
            assert responses[0].content == responses[1].content
    # The text is not empty -- otherwise the lines above compared nothing.
    assert files[0].text.strip() not in ("", "{}", '{"text":""}')
    assert _without(healths[0], "model", "device") == _without(healths[1], "model",
                                                               "device")
    assert (healths[0]["model"], healths[1]["model"]) == (T.FW_MODEL,
                                                          T.PARAKEET_MODEL)
    assert healths[1]["device"] == "cpu"


# --- The CLI form -----------------------------------------------------------

_SWITCHES = ("--host", "--port", "--compute-type", "--threads", "--device",
             "--engine")
_DEFAULTS = {"host": "0.0.0.0", "port": 9001, "compute_type": "int8",
             "threads": 4, "device": "auto", "engine": "faster-whisper"}


def _argv(selection, values):
    return [part for switch in selection for part in (switch, values[switch])]


@given(selection=st.lists(st.sampled_from(_SWITCHES), unique=True),
       host=st.from_regex(r"[0-9a-z.]{1,15}", fullmatch=True),
       port=st.integers(1, 65535), compute_type=st.sampled_from(COMPUTE_TYPES),
       threads=st.integers(1, 64), device=st.sampled_from(DEVICES),
       engine=st.sampled_from(("faster-whisper", "parakeet")))
def test_the_cli_form_keeps_its_defaults(selection, host, port, compute_type,
                                         threads, device, engine):
    """Every switch alone, in every order, and what is missing is the
    default -- ``--engine`` without a value hence ``faster-whisper``."""
    values = {"--host": host, "--port": str(port), "--compute-type": compute_type,
              "--threads": str(threads), "--device": device, "--engine": engine}
    provided = {"--host": host, "--port": port, "--compute-type": compute_type,
                "--threads": threads, "--device": device, "--engine": engine}
    args = server._build_parser().parse_args(_argv(selection, values))
    for switch in _SWITCHES:
        name = switch[2:].replace("-", "_")
        expected = provided[switch] if switch in selection else _DEFAULTS[name]
        assert getattr(args, name) == expected, (switch, getattr(args, name))


@given(value=st.text(max_size=12).filter(
            lambda s: s not in ("faster-whisper", "parakeet")),
       selection=st.lists(st.sampled_from(_SWITCHES[:-1]), unique=True),
       host=st.from_regex(r"[0-9a-z.]{1,15}", fullmatch=True),
       port=st.integers(1, 65535), threads=st.integers(1, 64))
def test_a_typo_in_the_engine_ends_with_code_two(value, selection, host,
                                                 port, threads):
    """"``--engine parkeet`` (typo) is rejected, exit 2, instead of silently
    landing somewhere -- ``choices`` as with ``--device``."

    The usage hints of argparse are caught, so that a real failure in the log
    does not get lost in them.
    """
    values = {"--host": host, "--port": str(port), "--compute-type": "int8",
              "--threads": str(threads), "--device": "cpu"}
    argv = _argv(selection, values) + ["--engine", value]
    with contextlib.redirect_stderr(io.StringIO()), \
            contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(SystemExit) as error:
            server._build_parser().parse_args(argv)
    assert error.value.code == 2, error.value.code
    # Counter-check: the set is exactly ENGINES -- otherwise the code 2
    # above would only prove that the switch does not exist at all.
    for good in ("faster-whisper", "parakeet"):
        assert server._build_parser().parse_args(["--engine", good]).engine == good


@given(host=st.from_regex(r"[0-9a-z.]{1,15}", fullmatch=True),
       port=st.integers(1, 65535), compute_type=st.sampled_from(COMPUTE_TYPES),
       threads=st.integers(1, 64), device=st.sampled_from(DEVICES),
       engine=st.sampled_from(("faster-whisper", "parakeet")))
def test_main_passes_the_engine_to_the_engine(host, port, compute_type, threads,
                                              device, engine):
    """The effect of the switch does not end at the parser: what ``main``
    reads builds the engine, and the address goes to the server. Without
    model and without process start -- engine, create_app and uvicorn are
    fakes here."""
    signature = inspect.signature(server.Engine.__init__)
    seen = {}
    created = []

    class _Engine:
        def __init__(self, *args, **kw):
            bound = signature.bind(self, *args, **kw)
            bound.apply_defaults()
            seen.update(bound.arguments)
            created.append(self)

    built = []

    def _app(engine):
        built.append(engine)
        return "app-fake"

    class _Uvicorn:
        def __init__(self):
            self.calls = []

        def run(self, app, **kw):
            self.calls.append((app, kw))

    uvicorn = _Uvicorn()
    argv = ["--host", host, "--port", str(port), "--compute-type", compute_type,
            "--threads", str(threads), "--device", device, "--engine", engine]
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(server, "Engine", _Engine))
        stack.enter_context(_patched(server, "create_app", _app))
        stack.enter_context(_module("uvicorn", uvicorn))
        if hasattr(server, "uvicorn"):   # in case it imports it at the head
            stack.enter_context(_patched(server, "uvicorn", uvicorn))
        assert server.main(argv) == 0
    assert seen["engine"] == engine
    assert seen["compute_type"] == compute_type
    assert seen["threads"] == threads
    assert seen["device"] == device
    assert built == created
    assert len(uvicorn.calls) == 1, uvicorn.calls
    app, kw = uvicorn.calls[0]
    assert app == "app-fake"
    assert (kw["host"], kw["port"]) == (host, port)


# --- The examples of the requester ------------------------------------------

def test_example_default_start_without_the_switch():
    """Without ``--engine`` the server starts with faster-whisper, so existing
    service definitions stay unchanged.
    """
    args = server._build_parser().parse_args(["--port", "9001", "--threads", "8"])
    assert (args.engine, args.device, args.host, args.port, args.compute_type,
            args.threads) == ("faster-whisper", "auto", "0.0.0.0", 9001, "int8", 8)
    start = _Start("faster-whisper", args.device, args.compute_type, args.threads,
                   "cuda")
    with _engine(start, engine_set=False) as setup:
        assert setup.loader.calls[0][1] == {"compute_type": "int8",
                                            "num_threads": 8, "device": "auto"}
        assert setup.recognizer_loader.calls == []
        assert setup.engine.engine == "faster-whisper"
        assert setup.engine.model == T.FW_MODEL
        assert setup.engine.device == "cuda"


def test_example_laptop_health_names_parakeet_and_cpu():
    """"Laptop, step (1) of the boundary: ``python -m sttich.server --engine
    parakeet --device cpu --host 127.0.0.1 --port 9001 --threads 4`` ->
    ``GET /health`` must say ``"model": "parakeet-tdt-0.6b-v3-int8"`` and
    ``"device": "cpu"``." """
    args = server._build_parser().parse_args(
        ["--engine", "parakeet", "--device", "cpu", "--host", "127.0.0.1",
         "--port", "9001", "--threads", "4"])
    assert (args.engine, args.device, args.host, args.port, args.threads) == \
        ("parakeet", "cpu", "127.0.0.1", 9001, 4)
    start = _Start(args.engine, args.device, args.compute_type, args.threads, "cpu")

    with _engine(start) as setup:
        body = _client(setup.engine).get("/health").json()
    assert body["model"] == "parakeet-tdt-0.6b-v3-int8"
    assert body["device"] == "cpu"
    assert set(body) == HEALTH_FIELDS


def test_example_parakeet_on_cuda_fails_before_any_loader():
    """"``--engine parakeet --device cuda`` ends in an error at start, BEFORE
    any loader is called; ``auto`` and ``cpu`` both mean cpu for Parakeet --
    there is nothing else that ``auto`` could silently load." """
    args = server._build_parser().parse_args(["--engine", "parakeet",
                                              "--device", "cuda"])
    assert (args.engine, args.device) == ("parakeet", "cuda")
    loader, recognizer_loader = _failed_start("parakeet", "int8", 4, "cuda")
    assert loader.calls == []
    assert recognizer_loader.calls == []
    for device in PARAKEET_DEVICES:
        with _engine(_Start("parakeet", device, "int8", 4, "cpu")) as setup:
            assert setup.engine.device == "cpu"


def test_example_parakeet_with_float32_fails_before_any_loader():
    """"``--compute-type`` not equal to ``int8`` together with ``--engine
    parakeet`` likewise ends in an error at start: the int8 is in the
    weights, and a start switch without effect should not silently pass." """
    args = server._build_parser().parse_args(["--engine", "parakeet",
                                              "--compute-type", "float32"])
    assert (args.engine, args.compute_type) == ("parakeet", "float32")
    loader, recognizer_loader = _failed_start("parakeet", "float32", 4, "cpu")
    assert loader.calls == []
    assert recognizer_loader.calls == []


def test_example_typo_parkeet_ends_with_code_two():
    """"``--engine parkeet`` (typo) is rejected, exit 2, instead of silently
    landing somewhere -- ``choices`` as with ``--device``." """
    with contextlib.redirect_stderr(io.StringIO()), \
            contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(SystemExit) as error:
            server._build_parser().parse_args(["--engine", "parkeet"])
    assert error.value.code == 2, error.value.code
    # Counter-check: the switch itself exists, and "parakeet" gets through.
    assert server._build_parser().parse_args(
        ["--engine", "parakeet"]).engine == "parakeet"
    # (changed 2026-10-07: third engine moonshine)
    assert server.ENGINES == ("faster-whisper", "parakeet", "moonshine")


def test_example_one_block_one_pass_one_queue_entry():
    """"Every block of the chunker and every file dictation goes through ONE
    ``_decode_block`` pass, one queue entry per step." """
    body = bytes(2 * 30 * SR)          # 30 s of silence, two blocks
    samples = _recording(20 * SR, 1)
    with _engine(_Start("parakeet", "cpu", "int8", 4, "cpu")) as setup:
        setup.engine.dictate(samples, "de")
        assert len(setup.recognizer.calls) == 1
        assert setup.gpu.priorities == [server.PRIO_DICTATION]

        setup.recognizer.calls.clear()
        setup.gpu.priorities.clear()
        session = setup.engine.new_stream_session("de")
        session.feed(body)
        session.finish()
        assert len(setup.recognizer.calls) == 2, len(setup.recognizer.calls)
        assert setup.gpu.priorities == [server.PRIO_DICTATION] * 2


def test_example_no_warmup_for_parakeet():
    """"No warmup for Parakeet: sherpa builds its ORT sessions in the
    constructor, there is no CUDA initialization to catch up. If the
    boundary shows a slow first request, that is an amendment, not a silent
    call."

    Counter-check: faster-whisper warms up as before (AE-1).
    """
    with _engine(_Start("parakeet", "cpu", "int8", 4, "cpu")) as setup:
        assert setup.recognizer.calls == [], setup.recognizer.calls
        assert setup.recognizer.streams == [], setup.recognizer.streams
        assert setup.gpu.priorities == [], setup.gpu.priorities
    with _engine(_Start("faster-whisper", "auto", "int8", 4, "cuda")) as setup:
        assert setup.warmup == 1, setup.warmup


def test_example_meetings_run_in_windows_of_fw_window_seconds():
    """"Meetings with Parakeet run in ``_fw_windows`` windows of
    ``FW_WINDOW_SECONDS`` (120 s < ``BLOCK_MAX_SECONDS`` 180 s, the ONNX
    export breaks beyond ~5 min) with meeting priority -- allowed, no target,
    no who-promise." """
    samples = _recording(310 * SR, 4)
    windows = T._fw_windows(samples)
    with _engine(_Start("parakeet", "cpu", "int8", 4, "cpu")) as setup:
        setup.engine.transcribe_meeting(samples, language="de")
        assert len(windows) >= 3, windows
        assert [len(a.samples) for a in setup.recognizer.calls] == \
            [hi - lo for lo, hi in windows]
        assert setup.gpu.priorities == [server.PRIO_MEETING] * len(windows)
