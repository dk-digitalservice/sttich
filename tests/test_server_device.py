# why: AE-1
"""Test for the server start in sttich/server.py (docs/architecture/asr-engine.md, AE-1).

AE-1 has two halves, and this test checks both against a loader and a
pipeline stub -- the oracle that the invariant itself names:

1. THE WINDOW RULE. A dictation -- the file like every block of the stream --
   goes through the decoder in ONE pass; a meeting in windows of
   ``FW_WINDOW_SECONDS``. The number of decoder calls IS the number of
   windows, and the windows tile the audio without gaps.
2. THE SEAM. The start configuration (device, compute_type, threads) reaches
   EXACTLY the loader and never the decoder call. Checked twice: as a state
   predicate (the arguments per call are verbatim the spec) and
   differentially (two start configurations produce call for call the same
   log records, including the warmup).

Three seams make this possible without network, without model cache, without
the 1.6-GB model and without real VAD: the loader, the model paths and the
VAD factory (docs/architecture/asr-engine.md,
"Engine takes loader and model paths as parameters"). That the start needs
nothing from the ``gpu`` extra (docs/architecture/operations.md,
"Local setup") is exactly that: a stub as loader suffices, the start loads
no more. So that a reach into the model cache is noticeable, without this
test needing to know the assembly names, ``server.models`` is set during
the start to a value that raises on EVERY access.

Oracles in detail:
- Reference implementation for the meeting windows: ``transcribe._fw_windows``
  (stable, not part of this test) -- alongside independently the state
  predicate "put together the pieces form the audio again, and none is
  longer than a window".
- Reference implementation for the stream blocks: a fresh ``stream.Chunker``
  with the same VAD stub (stable, tests BS-1..BS-5).
- Differential for the start configuration: the same audio through two or
  three engines with different device, compute_type and thread count.

The generators cross: requested device x resolved device (different, so the
attribute does not return the argument) x compute_type x thread count x
language x recording length (below, at and above the window boundary) x
amplitude profile x speech regions x VAD report delay x VAD window size x
byte chunking of the stream x number of sessions per engine x set and
omitted CLI flags in every order.

The warmup is itself a decoder call and does not belong to "every dictation":
it stands at the beginning of the log records, is subtracted for the window
rule and carried along in the differential comparison -- its arguments must
not differ between two start configurations either.

Umlauts are written as ae/oe/ue as in the rest of the test suite, also in
the verbatim examples.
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
COMPUTE_TYPES = ("int8", "float32", "float16", "int8_float16")
LANGUAGES = ("de", "en", "fr", "nl", "zh")


# --- Utilities ----------------------------------------------------------------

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
    """Hangs a module into ``sys.modules`` and removes it again."""
    old = sys.modules.get(name)
    sys.modules[name] = value
    try:
        yield
    finally:
        if old is None:
            del sys.modules[name]
        else:
            sys.modules[name] = old


class _Forbidden:
    """Every attribute access is an error.

    This catches it when the start with passed paths reaches the network or
    the model cache -- without this test needing to know the assembly names.
    """

    def __init__(self, what):
        self._what = what

    def __getattr__(self, name):
        raise AssertionError(
            f"start touched {self._what}.{name}; with passed paths it must "
            "not reach the network or the cache")


# --- Stubs ---------------------------------------------------------------------

_Call = namedtuple("_Call", "samples kwargs")


class _Pipeline:
    """Stub of the faster-whisper pipeline: records every decoder call.

    Exactly the two points the server uses: ``transcribe`` and the chain
    ``model.model.device`` (faster-whisper 1.2.1 internals, already
    established in scripts/fw_eval.py). It takes the audio only
    positionally -- if the server passed it as a keyword, that would be a
    different call.
    """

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
    """Stub of the model loader: records WHAT reached it."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.calls = []

    def __call__(self, *args, **kw):
        self.calls.append((args, dict(kw)))
        return self.pipeline


_Speech = namedtuple("_Speech", "start samples")


class _Vad:
    """Stub of the sherpa-Silero-VAD: exactly the five points of the chunker.

    Reports each predefined region once its end plus ``delay`` samples have
    been fed -- like sherpa, which only knows a region after its end.
    It decides only WHERE to cut; that the chunker does it right is proven
    by its own test (docs/architecture/chunking.md).
    """

    def __init__(self, window_size=512, regions=(), delay=0):
        self.config = SimpleNamespace(
            silero_vad=SimpleNamespace(window_size=int(window_size)))
        self.fed = 0
        self._regions = [(int(a), int(b)) for a, b in regions]
        self._delay = int(delay)
        self._next = 0
        self._reported = []

    def accept_waveform(self, samples):
        window = self.config.silero_vad.window_size
        assert len(samples) == window, f"VAD got {len(samples)} instead of {window}"
        assert samples.dtype == np.float32, samples.dtype
        self.fed += window
        while self._next < len(self._regions):
            start, end = self._regions[self._next]
            if end + self._delay > self.fed:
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
    """Stub of the VAD factory: one VAD per session, and it records
    which path and how many threads it was called with."""

    def __init__(self, window_size=512, regions=(), delay=0):
        self.calls = []
        self.built = []
        self._build_spec = (window_size, tuple(regions), delay)

    def __call__(self, path, threads):
        self.calls.append((path, threads))
        window, regions, delay = self._build_spec
        vad = _Vad(window, regions, delay)
        self.built.append(vad)
        return vad


class _Gpu:
    """Stub of the GPU queue: computes every step immediately in the caller.

    No thread -- a property test builds hundreds of engines, and the order
    of decoder calls is then the order of the code. Records the priorities.
    """

    def __init__(self, pending=0):
        self.priorities = []
        self._pending = int(pending)

    def submit(self, priority, fn):
        self.priorities.append(priority)
        fut = Future()
        try:
            fut.set_result(fn())
        except BaseException as exc:  # like GpuQueue: forward to the caller
            fut.set_exception(exc)
        return fut

    def pending(self):
        return self._pending


_Setup = namedtuple("_Setup", "engine pipeline loader factory gpu paths warmup")
_Start = namedtuple("_Start", "device compute_type threads resolved")

starts = st.builds(
    _Start,
    device=st.sampled_from(DEVICES),
    compute_type=st.sampled_from(COMPUTE_TYPES),
    threads=st.integers(min_value=1, max_value=32),
    resolved=st.sampled_from(("cpu", "cuda", "cuda:0")),
)


@contextlib.contextmanager
def _engine(start, *, fw_segments=(), window_size=512, regions=(), delay=0):
    """An engine with all three seams patched: no network, no cache, no
    model, no real VAD, no thread.

    ``warmup`` is the number of decoder calls that already happened at
    start; everything after is dictation, stream or meeting.
    """
    pipeline = _Pipeline(start.resolved, fw_segments)
    loader = _Loader(pipeline)
    paths = models.ModelPaths(vad="vad-attrappe.onnx", embedding="emb-attrappe.onnx")
    factory = _VadFactory(window_size, regions, delay)
    gpu = _Gpu()
    with _patched(server, "GpuQueue", lambda: gpu), \
            _patched(server, "models", _Forbidden("models")):
        engine = server.Engine(start.compute_type, start.threads, start.device,
                               loader=loader, paths=paths, vad_factory=factory)
        yield _Setup(engine, pipeline, loader, factory, gpu, paths,
                     len(pipeline.calls))


# --- Audio -------------------------------------------------------------------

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
    """Recording of speech and silence, float32, deterministic from ``seed``.

    Deterministic because the same audio must run twice through two start
    configurations: if the differential comparison hanged on noise, it would
    prove nothing.
    """
    rng = np.random.default_rng(seed + 1)
    samples = np.zeros(int(length), dtype=np.float32)
    segments = _segments(length, seed)
    for lo, hi in segments:
        samples[lo:hi] = (rng.standard_normal(hi - lo) * 0.3).astype(np.float32)
    return samples, segments


def _pcm(length, seed):
    """The same recording as PCM s16le and as float32, bit-exact conversion."""
    rng = np.random.default_rng(seed + 2)
    values = np.zeros(int(length), dtype="<i2")
    segments = _segments(length, seed)
    for lo, hi in segments:
        values[lo:hi] = rng.integers(-9000, 9000, hi - lo).astype("<i2")
    floats = values.astype(np.float32) / stream.PCM_FULL_SCALE
    return values.tobytes(), floats, segments


def _chunk(data, sizes):
    """Splits the body into chunks of the given sizes (remainder last)."""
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


# --- The spec ------------------------------------------------------------------

def _expected_kwargs(language):
    """The arguments of the decoder call as AE-1 fixes them -- and nothing
    more: no device, no compute_type, no thread."""
    return {"language": language, "beam_size": T.FW_BEAM_SIZE,
            "batch_size": T.FW_BATCH_SIZE, "word_timestamps": True}


def _check_expected_kwargs(calls, language):
    assert calls, "no decoder call recorded"
    for call in calls:
        assert call.kwargs == _expected_kwargs(language), call.kwargs
        assert call.kwargs["word_timestamps"] is True


def _log_records(pipeline):
    """The log records of all decoder calls: per call the audio and the
    arguments, in call order."""
    return [(a.samples, sorted((k, repr(v)) for k, v in a.kwargs.items()))
            for a in pipeline.calls]


def _same_log_records(left, right):
    if len(left) != len(right):
        return False
    return all(kw_l == kw_r and np.array_equal(s_l, s_r)
               for (s_l, kw_l), (s_r, kw_r) in zip(left, right))


def _fw_segment(start, end, text):
    """A segment as faster-whisper provides it (without word times)."""
    return SimpleNamespace(start=float(start), end=float(end), text=text, words=None)


# --- AE-1, the seam ----------------------------------------------------------

@given(start=starts)
def test_start_config_reaches_exactly_once_exactly_the_loader(start):
    """The loader is called ONCE, with exactly three keywords, and its
    return value IS the pipeline. The device in the attribute is the RESOLVED
    one: it comes from the pipeline, not from the argument."""
    with _engine(start) as setup:
        assert len(setup.loader.calls) == 1, setup.loader.calls
        args, kwargs = setup.loader.calls[0]
        assert args == (), args
        assert set(kwargs) == {"compute_type", "num_threads", "device"}, kwargs
        assert kwargs == {"compute_type": start.compute_type,
                          "num_threads": start.threads,
                          "device": start.device}
        assert setup.engine.pipeline is setup.pipeline
        assert setup.engine.paths is setup.paths
        assert setup.engine.threads == start.threads
        assert setup.engine.device == start.resolved
        assert setup.engine.device == setup.pipeline.model.model.device
        assert setup.engine.jobs == {}
        # The VAD is created per session, not at start.
        assert setup.factory.calls == []


@given(start=starts, language=st.sampled_from(LANGUAGES), duration=st.integers(2, 3400),
       seed=st.integers(0, 2 ** 24))
def test_no_start_config_in_decoder_call(start, language, duration, seed):
    """No call of the decoder -- not even the warmup -- names the device,
    the compute_type or the thread count.

    The ``num_threads`` from ``dictate`` is exactly why no counterexample:
    it reaches the fallback loader of ``transcribe_faster_whisper``, not the
    decoder call, because a pipeline is always present.
    """
    samples, _ = _recording(duration * SR // 10, seed)
    forbidden = {"device", "compute_type", "cpu_threads", "num_threads", "threads"}
    with _engine(start) as setup:
        setup.engine.dictate(samples, language)
        setup.engine.transcribe_meeting(samples, language=language)
        assert setup.pipeline.calls
        for call in setup.pipeline.calls:
            assert set(call.kwargs) & forbidden == set(), call.kwargs
            for value in call.kwargs.values():
                assert value != start.device, call.kwargs
                assert value != start.compute_type, call.kwargs


@given(many=st.lists(starts, min_size=2, max_size=3), language=st.sampled_from(LANGUAGES),
       duration=st.integers(2, 3400), seed=st.integers(0, 2 ** 24))
@example(many=[_Start("cuda", "int8", 4, "cuda"), _Start("cpu", "int8", 4, "cpu")],
         language="de", duration=3000, seed=7)
@example(many=[_Start("cpu", "int8", 8, "cpu"), _Start("cpu", "float32", 8, "cpu")],
         language="de", duration=1200, seed=11)
def test_decoder_log_records_same_across_all_start_configs(
        many, language, duration, seed):
    """The differential half of AE-1: same audio, same language,
    different start configurations -- call for call the same log records.

    The first example is the A/B measurement on a GPU server (``--device cpu``
    against the GPU of the same machine), the second ``--compute-type
    float32`` as the answer to CPU accuracy: same decoder, a different
    loader.
    """
    samples, _ = _recording(duration * SR // 10, seed)
    log_records_list = []
    loader_args = []
    for start in many:
        with _engine(start) as setup:
            setup.engine.dictate(samples, language)
            setup.engine.transcribe_meeting(samples, language=language)
            log_records_list.append(_log_records(setup.pipeline))
            loader_args.append(setup.loader.calls[0][1])
            _check_expected_kwargs(setup.pipeline.calls[setup.warmup:], language)
    for records in log_records_list[1:]:
        assert _same_log_records(records, log_records_list[0]), \
            [[kw for _, kw in p] for p in log_records_list]
    # Counter-check: the configurations were really different, otherwise the
    # comparison above would have had nothing to do.
    if len({(s.device, s.compute_type, s.threads) for s in many}) > 1:
        assert len({tuple(sorted(a.items())) for a in loader_args}) > 1


# --- AE-1, the window rule --------------------------------------------------

@given(start=starts, language=st.sampled_from(LANGUAGES), duration=st.integers(2, 3400),
       seed=st.integers(0, 2 ** 24))
@example(start=_Start("cpu", "int8", 4, "cpu"), language="de", duration=3000, seed=3)
@example(start=_Start("auto", "int8", 4, "cuda"), language="de", duration=1200, seed=3)
@example(start=_Start("auto", "int8", 4, "cuda"), language="de", duration=1201, seed=3)
def test_dictation_one_pass_meeting_one_window_per_call(start, language, duration, seed):
    """A dictation is exactly ONE decoder call over the whole audio; a
    meeting one per window of FW_WINDOW_SECONDS, and the windows tile the
    audio without gaps. Priority: dictation 0, meeting 1.
    """
    samples, _ = _recording(duration * SR // 10, seed)
    windows = T._fw_windows(samples)
    with _engine(start) as setup:
        setup.pipeline.calls.clear()          # the warmup is no dictation
        setup.gpu.priorities.clear()
        setup.engine.dictate(samples, language)
        dictation = list(setup.pipeline.calls)
        assert len(dictation) == 1, len(dictation)
        assert np.array_equal(dictation[0].samples, samples)
        assert setup.gpu.priorities == [server.PRIO_DICTATION]

        setup.pipeline.calls.clear()
        setup.gpu.priorities.clear()
        progress = []
        setup.engine.transcribe_meeting(samples, language=language,
                                        on_block=lambda d, g: progress.append((d, g)))
        meeting = list(setup.pipeline.calls)
        assert len(meeting) == len(windows), (len(meeting), len(windows))
        assert [len(a.samples) for a in meeting] == [hi - lo for lo, hi in windows]
        assert np.array_equal(np.concatenate([a.samples for a in meeting]), samples)
        assert max(len(a.samples) for a in meeting) <= T.FW_WINDOW_SECONDS * SR
        assert setup.gpu.priorities == [server.PRIO_MEETING] * len(windows)
        assert progress[0] == (0, len(windows))
        assert progress[-1] == (len(windows), len(windows))
        _check_expected_kwargs(dictation + meeting, language)

    if len(samples) <= T.FW_WINDOW_SECONDS * SR:
        assert len(windows) == 1, windows
    else:
        assert len(windows) >= 2, windows


@given(pair=st.lists(starts, min_size=2, max_size=2), language=st.sampled_from(LANGUAGES),
       duration=st.integers(200, 700), seed=st.integers(0, 2 ** 24),
       sizes=st.lists(st.integers(1, 400000), min_size=1, max_size=8),
       window_size=st.sampled_from((256, 512, 1024)), delay=st.integers(0, 4096),
       sessions=st.integers(1, 3))
def test_every_stream_block_is_one_pass(pair, language, duration, seed, sizes,
                                        window_size, delay, sessions):
    """Every block of the stream goes through the same decoder in ONE pass,
    with dictation priority -- and the block order does not depend on the
    start configuration.

    Reference for the blocks: a fresh ``stream.Chunker`` with the same VAD
    stub (stable, tests BS-1..BS-5). Too-short blocks (below 0.1 s) are not
    decoded by the stable ``transcribe`` side, but the stream does sequence
    them; the reference separates that.

    Each session gets its OWN VAD from the factory -- the sherpa VAD is
    stateful, and two sessions must not share one.
    """
    raw, floats, segments = _pcm(duration * SR // 10, seed)

    reference = stream.Chunker(_Vad(window_size, segments, delay))
    blocks = reference.feed(floats) + reference.finish()
    decoded = [b for b in blocks if len(b.samples) >= SR // 10]

    log_records_list = []
    for start in pair:
        with _engine(start, window_size=window_size, regions=segments,
                    delay=delay) as setup:
            setup.pipeline.calls.clear()
            setup.gpu.priorities.clear()
            open_sessions = [setup.engine.new_stream_session(language)
                             for _ in range(sessions)]
            assert setup.factory.calls == [(setup.paths.vad, start.threads)] * sessions
            assert len({id(v) for v in setup.factory.built}) == sessions

            for chunk in _chunk(raw, sizes):
                open_sessions[0].feed(chunk)
            open_sessions[0].finish()

            assert setup.factory.built[0].fed > 0
            for vad in setup.factory.built[1:]:
                assert vad.fed == 0

            calls = list(setup.pipeline.calls)
            assert len(calls) == len(decoded), (len(calls), len(decoded))
            for call, block in zip(calls, decoded):
                assert np.array_equal(call.samples, block.samples)
            _check_expected_kwargs(calls, language)
            assert setup.gpu.priorities == [server.PRIO_DICTATION] * len(blocks)
            log_records_list.append(_log_records(setup.pipeline))
    assert _same_log_records(log_records_list[0], log_records_list[1])


def test_contract_engine_signature_defaults():
    """Without arguments the start configuration is int8, 4 threads,
    ``auto`` -- exactly the default start of a GPU server."""
    pipeline = _Pipeline("cuda")
    loader = _Loader(pipeline)
    paths = models.ModelPaths(vad="vad-attrappe.onnx", embedding="emb-attrappe.onnx")
    gpu = _Gpu()
    with _patched(server, "GpuQueue", lambda: gpu), \
            _patched(server, "models", _Forbidden("models")):
        engine = server.Engine(loader=loader, paths=paths,
                               vad_factory=_VadFactory())
    assert loader.calls[0][1] == {"compute_type": "int8", "num_threads": 4,
                                  "device": "auto"}
    assert engine.threads == 4


# --- Contract: the constants that AE-1 names ---------------------------------

def test_contract_decoder_constants():
    """AE-1 names model, beam, batch and window by name; these are the values
    from the interface spec."""
    assert T.FW_MODEL == "large-v3-turbo"
    assert T.FW_BEAM_SIZE == 5
    assert T.FW_BATCH_SIZE == 8
    assert T.FW_WINDOW_SECONDS == 120.0
    assert (server.PRIO_DICTATION, server.PRIO_MEETING) == (0, 1)


# --- The CLI form ------------------------------------------------------------

_FLAGS = ("--host", "--port", "--compute-type", "--threads", "--device")
_DEFAULTS = {"host": "0.0.0.0", "port": 9001, "compute_type": "int8",
             "threads": 4, "device": "auto"}


def _argv(selection, values):
    return [part for flag in selection for part in (flag, values[flag])]


@given(selection=st.lists(st.sampled_from(_FLAGS), unique=True),
       host=st.from_regex(r"[0-9a-z.]{1,15}", fullmatch=True),
       port=st.integers(1, 65535), compute_type=st.sampled_from(COMPUTE_TYPES),
       threads=st.integers(1, 64), device=st.sampled_from(DEVICES))
def test_cli_form_keeps_its_defaults(selection, host, port, compute_type,
                                     threads, device):
    """Each flag individually, in every order, and what is missing is the
    default -- ``--device`` without a value so ``auto``."""
    values = {"--host": host, "--port": str(port), "--compute-type": compute_type,
              "--threads": str(threads), "--device": device}
    set_flags = {"--host": host, "--port": port, "--compute-type": compute_type,
                 "--threads": threads, "--device": device}
    args = server._build_parser().parse_args(_argv(selection, values))
    for flag in _FLAGS:
        name = flag[2:].replace("-", "_")
        expected = set_flags[flag] if flag in selection else _DEFAULTS[name]
        assert getattr(args, name) == expected, (flag, getattr(args, name))


@given(value=st.text(max_size=12).filter(lambda s: s not in DEVICES),
       selection=st.lists(st.sampled_from(_FLAGS[:-1]), unique=True),
       host=st.from_regex(r"[0-9a-z.]{1,15}", fullmatch=True),
       port=st.integers(1, 65535), threads=st.integers(1, 64))
def test_unknown_device_rejected_not_passed_through(value, selection, host,
                                                    port, threads):
    """The set is exactly {auto, cuda, cpu}: anything else ends the start
    with code 2, instead of going silently to CTranslate2. The usage
    messages of argparse are caught so that a real failure in the log does
    not get lost in them."""
    values = {"--host": host, "--port": str(port), "--compute-type": "int8",
              "--threads": str(threads)}
    argv = _argv(selection, values) + ["--device", value]
    with contextlib.redirect_stderr(io.StringIO()), \
            contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(SystemExit) as err:
            server._build_parser().parse_args(argv)
    assert err.value.code == 2, err.value.code


@given(host=st.from_regex(r"[0-9a-z.]{1,15}", fullmatch=True),
       port=st.integers(1, 65535), compute_type=st.sampled_from(COMPUTE_TYPES),
       threads=st.integers(1, 64), device=st.sampled_from(DEVICES))
def test_main_passes_start_config_to_engine(host, port, compute_type,
                                            threads, device):
    """The effect of the flag does not end at the parser: what ``main``
    reads builds the engine, and the address goes to the server. Without
    model and without process start -- Engine, create_app and uvicorn are
    stubs here."""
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
        return "app-attrappe"

    class _Uvicorn:
        def __init__(self):
            self.calls = []

        def run(self, app, **kw):
            self.calls.append((app, kw))

    uvicorn = _Uvicorn()
    argv = ["--host", host, "--port", str(port), "--compute-type", compute_type,
            "--threads", str(threads), "--device", device]
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(server, "Engine", _Engine))
        stack.enter_context(_patched(server, "create_app", _app))
        stack.enter_context(_module("uvicorn", uvicorn))
        if hasattr(server, "uvicorn"):   # in case it imports it at module head
            stack.enter_context(_patched(server, "uvicorn", uvicorn))
        assert server.main(argv) == 0
    assert seen["compute_type"] == compute_type
    assert seen["threads"] == threads
    assert seen["device"] == device
    assert built == created
    assert len(uvicorn.calls) == 1, uvicorn.calls
    app, kw = uvicorn.calls[0]
    assert app == "app-attrappe"
    assert (kw["host"], kw["port"]) == (host, port)


# --- The examples of the requester (goal.examples) --------------------------

def test_example_default_start_without_the_flag():
    """Without ``--device`` the server resolves ``auto`` (the GPU if there is
    one), so existing service definitions stay unchanged.
    """
    args = server._build_parser().parse_args(["--port", "9001", "--threads", "8"])
    assert (args.device, args.host, args.port, args.compute_type, args.threads) == \
        ("auto", "0.0.0.0", 9001, "int8", 8)
    with _engine(_Start(args.device, args.compute_type, args.threads, "cuda")) as setup:
        assert setup.loader.calls[0][1] == {"compute_type": "int8", "num_threads": 8,
                                            "device": "auto"}
        assert setup.engine.device == "cuda"


def test_example_laptop_starts_explicitly_on_cpu():
    """Laptop, step (1) of the boundary: ``python -m sttich.server --device cpu
    --host 127.0.0.1 --port 9001 --threads <cores>``" -- what ``/health``
    makes of that is checked by tests/test_server_interface.py (SA-3)."""
    args = server._build_parser().parse_args(
        ["--device", "cpu", "--host", "127.0.0.1", "--port", "9001", "--threads", "8"])
    assert (args.device, args.host, args.port, args.threads) == \
        ("cpu", "127.0.0.1", 9001, 8)
    with _engine(_Start(args.device, args.compute_type, args.threads, "cpu")) as setup:
        assert setup.loader.calls[0][1] == {"compute_type": "int8", "num_threads": 8,
                                            "device": "cpu"}
        assert setup.engine.device == "cpu"


def test_example_typo_gpu_rejected():
    """``--device gpu`` (typo) is rejected, exit 2, instead of being passed
    silently to CTranslate2: the set is exactly {auto, cuda, cpu}."""
    with contextlib.redirect_stderr(io.StringIO()):
        with pytest.raises(SystemExit) as err:
            server._build_parser().parse_args(["--device", "gpu"])
    assert err.value.code == 2


def test_example_300_seconds_are_three_windows_and_one_dictation():
    """The window rule at the measured number: 300 s of audio yield three
    meeting windows and exactly one dictation."""
    samples, _ = _recording(300 * SR, 5)
    with _engine(_Start("cpu", "int8", 4, "cpu")) as setup:
        setup.pipeline.calls.clear()
        setup.engine.transcribe_meeting(samples)        # no language: default "de"
        meeting = len(setup.pipeline.calls)
        assert setup.pipeline.calls[0].kwargs == _expected_kwargs("de")   # default lang
        setup.pipeline.calls.clear()
        setup.engine.dictate(samples, "de")
        assert (meeting, len(setup.pipeline.calls)) == (3, 1)


def test_example_same_decoding_on_cpu_and_gpu():
    """On a GPU server ``--device cpu`` is the A/B measurement against the GPU
    OF THE SAME machine: same decoding, only a different loader" -- and the
    answer to CPU accuracy is ``--compute-type float32``, never a device
    branch in the code."""
    samples, _ = _recording(300 * SR, 9)
    segments = [_fw_segment(0.0, 1.0, "Hallo")]
    log_records_list = []
    for start in (_Start("cuda", "int8", 8, "cuda"),
                  _Start("cpu", "int8", 8, "cpu"),
                  _Start("cpu", "float32", 2, "cpu")):
        with _engine(start, fw_segments=segments) as setup:
            result = setup.engine.dictate(samples, "de")
            setup.engine.transcribe_meeting(samples, language="de")
            log_records_list.append(_log_records(setup.pipeline))
            assert [s.text for s in result] == ["Hallo"]
    assert _same_log_records(log_records_list[0], log_records_list[1])
    assert _same_log_records(log_records_list[1], log_records_list[2])
