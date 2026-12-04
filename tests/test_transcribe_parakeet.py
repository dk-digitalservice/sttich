# reason: AE-4
"""Test for the Parakeet step in sttich/transcribe.py (asr-engine.md, AE-4).

This test covers the TRANSCRIBE half of AE-4 -- the step itself, without a
server. The other half (which loader at startup, which priority in the
queue, the single Recognizer instance) is in tests/test_server_engine.py.

What is proven here:

1. THE WINDOW RULE. ``window_seconds=None`` means exactly ONE decode call
   over the ENTIRE input array; otherwise exactly one per window from
   ``_fw_windows(samples, window_seconds)``, and the windows tile the audio
   without gaps. Each decode pass is exactly ONE ``run(step)`` -- i.e. one
   queue entry.
2. THE THRESHOLD. Fewer than ``TARGET_SAMPLE_RATE // 10`` samples yield
   ``[]``, and NEITHER a decode call NOR a ``run(step)`` occurs.
3. THE VALUES. Each segment is shifted by the window start and split at
   token gaps over ``GAP_THRESHOLD_SECONDS``.
4. THE SEAM. ``language`` reaches neither the loader nor the decode call;
   ``num_threads`` reaches exclusively the loader, and only when no
   ``pipeline`` was passed.

Oracles in detail:
- Reference implementation for the windows: ``transcribe._fw_windows``
  (stable, not under test here) -- alongside an independent state
  predicate: "the pieces laid end-to-end reproduce the audio".
- Reference implementation for the segments: ``_reference`` in this file,
  deliberately written from scratch and NOT imported from ``sttich``. An
  oracle that uses the splitter under test only checks itself.
- Differential: two languages and two thread counts produce call-for-call
  the same decode log records and the same segment list.

The Recognizer stub implements EXACTLY the four points that asr-engine.md
lists (``create_stream``, ``accept_waveform(sample_rate, samples)``,
``decode_stream``, ``stream.result`` with ``.text``, ``.tokens``,
``.timestamps`` and optional ``.durations``) -- nothing more, so the test
does not end up checking the stub instead of the code. Never a model,
never sherpa, never the network.

The local times of a plan stay under 5.5 s and the smallest window length
stays over 7 s (``window_seconds`` from 12 s, emergency cut at most
``FW_CUT_SEARCH_SECONDS`` earlier): so the expected segment sequence is
ascending across all windows, and the comparison does not depend on
whether the step sorts once more at the end.

Umlauts are written as ae/oe/ue throughout the test suite, including in
the verbatim examples.
"""

import contextlib
import inspect
from collections import namedtuple

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from sttich import audio, models
from sttich import transcribe as T

SR = audio.TARGET_SAMPLE_RATE
THRESHOLD = SR // 10
LANGUAGES = ("de", "en", "fr", "nl", "zh")
KINDS = ("voll", "ohne_durations", "ohne_timestamps", "nur_text", "leer")
# From 12 s every window is longer than the 5.5 s that a plan occupies at
# most: the emergency cut is at most FW_CUT_SEARCH_SECONDS earlier.
WINDOWS = (None, 12.0, 30.0, T.FW_WINDOW_SECONDS)
PATHS = models.ModelPaths(
    vad="vad-attrappe.onnx", embedding="emb-attrappe.onnx",
    encoder="encoder-attrappe.onnx", decoder="decoder-attrappe.onnx",
    joiner="joiner-attrappe.onnx", tokens="tokens-attrappe.txt")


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


def _recording(length, seed):
    """Recording of speech and silence, float32, deterministic from ``seed``.

    Deterministic because the same audio must run through various
    configurations: if the differential comparison hinged on the
    noise, it would prove nothing.
    """
    rng = np.random.default_rng(seed + 1)
    samples = np.zeros(int(length), dtype=np.float32)
    count = int(rng.integers(0, 6))
    bounds = sorted(int(x) for x in rng.integers(0, max(int(length), 1), 2 * count))
    for lo, hi in zip(bounds[::2], bounds[1::2]):
        if hi > lo:
            samples[lo:hi] = (rng.standard_normal(hi - lo) * 0.3).astype(np.float32)
    return samples


# --- Blueprints for decode results ---------------------------------------------

_Blueprint = namedtuple("_Blueprint", "text tokens timestamps durations")

# A pause of 0.71 s is over GAP_THRESHOLD_SECONDS (0.7) and splits,
# 1.1 s likewise; 0.15 and 0.4 do not split. This way the generator
# crosses the split axis in every result.
_STEPS = (0.15, 0.4, 0.71, 1.1)


def _plan(seed, index, kind):
    """The result of the ``index``-th decode call, deterministic.

    ``durations=None`` means: the attribute is entirely missing from the
    result -- it is optional per asr-engine.md and fetched via ``getattr``.
    """
    rng = np.random.default_rng((int(seed) * 7919 + index) % (2 ** 32))
    count = int(rng.integers(1, 6))
    tokens = [f" w{index}-{i}" if i % 3 else f"x{index}-{i}" for i in range(count)]
    times = [round(float(t), 4)
             for t in np.cumsum(rng.choice(_STEPS, size=count))]
    durations = [round(float(d), 4) for d in rng.uniform(0.02, 0.12, count)]
    text = "".join(tokens).strip()
    if kind == "ohne_durations":
        return _Blueprint(text, tokens, times, None)
    if kind == "ohne_timestamps":
        return _Blueprint(text, tokens, [], durations)
    if kind == "nur_text":
        return _Blueprint(text, [], [], None)
    if kind == "leer":
        return _Blueprint("", [], [], None)
    return _Blueprint(text, tokens, times, durations)


def _reference(plan, length, offset):
    """Reference implementation: what must result from ONE decode result.

    Deliberately written from scratch and not imported from ``sttich``.
    Splits at token gaps over ``GAP_THRESHOLD_SECONDS``, adds ``offset`` to
    every time and discards empty text; without usable token times the
    whole block remains ONE segment over its full length.
    """
    durations = list(plan.durations or [])
    if not plan.tokens or len(plan.timestamps) != len(plan.tokens):
        text = plan.text.strip()
        return [(offset, offset + length / SR, text)] if text else []
    cuts = [0]
    for i in range(1, len(plan.tokens)):
        if plan.timestamps[i] - plan.timestamps[i - 1] > T.GAP_THRESHOLD_SECONDS:
            cuts.append(i)
    cuts.append(len(plan.tokens))
    out = []
    for a, b in zip(cuts, cuts[1:]):
        text = "".join(plan.tokens[a:b]).strip()
        duration = durations[b - 1] if b - 1 < len(durations) else 0.0
        if text:
            out.append((offset + plan.timestamps[a],
                        offset + plan.timestamps[b - 1] + duration, text))
    return out


# --- Stubs ---------------------------------------------------------------------

_Decode = namedtuple("_Decode", "sample_rate samples")


class _Stream:
    """Stub of the sherpa stream: ``accept_waveform`` and ``result``.

    It accepts audio as (sample_rate, samples); each stream tolerates
    exactly one ``accept_waveform`` and one ``decode_stream``, and
    ``result`` before decoding is an error.
    """

    def __init__(self):
        self.sample_rate = None
        self.fed = None
        self.done = False
        self._result = None

    def accept_waveform(self, sample_rate, samples):
        assert self.fed is None, "accept_waveform called twice on one stream"
        assert isinstance(sample_rate, int), type(sample_rate)
        assert isinstance(samples, np.ndarray), type(samples)
        assert samples.dtype == np.float32, samples.dtype
        self.sample_rate = sample_rate
        self.fed = np.array(samples, copy=True)

    def _set(self, plan):
        self._result = _Result(plan)
        self.done = True

    @property
    def result(self):
        assert self.done, "result read before decode_stream ran"
        return self._result


class _Result:
    """Exactly the points that asr-engine.md lists for the result."""

    def __init__(self, plan):
        self.text = plan.text
        self.tokens = list(plan.tokens)
        self.timestamps = list(plan.timestamps)
        if plan.durations is not None:      # optional, fetched per getattr
            self.durations = list(plan.durations)


class _Recognizer:
    """Stub of the sherpa Recognizer: exactly the four domain points.

    Logs every decode call with the audio it saw and which result it
    produced for it.
    """

    def __init__(self, seed=0, kind="voll"):
        self.calls = []       # _Decode per decode_stream
        self.plans = []       # the blueprint of the respective result
        self.streams = []
        self._seed = seed
        self._kind = kind

    def create_stream(self):
        stream = _Stream()
        self.streams.append(stream)
        return stream

    def decode_stream(self, stream):
        assert any(s is stream for s in self.streams), "foreign stream"
        assert stream.fed is not None, "decode_stream without accept_waveform"
        assert not stream.done, "decode_stream called twice on one stream"
        plan = _plan(self._seed, len(self.calls), self._kind)
        self.calls.append(_Decode(stream.sample_rate, stream.fed))
        self.plans.append(plan)
        stream._set(plan)


class _RecognizerLoader:
    """Stub of the Parakeet loader: records WHAT reached it."""

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.calls = []

    def __call__(self, *args, **kw):
        self.calls.append((args, dict(kw)))
        return self.recognizer


class _Run:
    """Stub of the ``run`` hook (= one queue entry).

    Counts how many decode calls fall INSIDE a step: exactly one per
    entry, that is half the invariant.
    """

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.decoded = []     # per run call, the number of decode calls within

    def __call__(self, step):
        assert callable(step), type(step)
        before = len(self.recognizer.calls)
        result = step()
        self.decoded.append(len(self.recognizer.calls) - before)
        return result


# --- Calls and log records -------------------------------------------------------

def _windows(samples, window_seconds):
    """The windows that AE-4 requires -- ``None`` is ONE pass over everything."""
    if window_seconds is None:
        return [(0, len(samples))]
    return T._fw_windows(samples, window_seconds)


def _expected(recognizer, windows):
    """The segment list that MUST follow from the log records (values, not form)."""
    out = []
    for plan, (i0, i1) in zip(recognizer.plans, windows):
        out.extend(_reference(plan, i1 - i0, i0 / SR))
    return out


def _check_segments(actual, expected):
    assert len(actual) == len(expected), (len(actual), len(expected))
    assert all(isinstance(s, T.TranscriptSegment) for s in actual), actual
    for seg, (start, end, text) in zip(actual, expected):
        assert seg.text == text, (seg.text, text)
        assert seg.start == pytest.approx(start, abs=1e-6), (seg.start, start)
        assert seg.end == pytest.approx(end, abs=1e-6), (seg.end, end)
    assert [s.start for s in actual] == sorted(s.start for s in actual)


def _log_records(recognizer):
    """The decode log records: per call the sample rate and the audio."""
    return [(c.sample_rate, c.samples) for c in recognizer.calls]


def _same_log_records(left, right):
    if len(left) != len(right):
        return False
    return all(sr_l == sr_r and np.array_equal(s_l, s_r)
               for (sr_l, s_l), (sr_r, s_r) in zip(left, right))


# (duration in tenths of a second, seed) -- a pair so that every property can
# rebuild the same recording deterministically.
daten = st.tuples(st.integers(1, 2600), st.integers(0, 2 ** 24))


# --- AE-4: the window rule -------------------------------------------------------

@given(daten=daten, window=st.sampled_from(WINDOWS), kind=st.sampled_from(KINDS),
       language=st.sampled_from(LANGUAGES), threads=st.integers(1, 32),
       with_run=st.booleans())
@example(daten=(3000, 5), window=None, kind="voll", language="de", threads=4,
         with_run=True)
@example(daten=(3000, 5), window=T.FW_WINDOW_SECONDS, kind="voll",
         language="de", threads=4, with_run=True)
@example(daten=(1, 5), window=None, kind="voll", language="de", threads=4,
         with_run=True)
def test_one_pass_per_window_and_one_queue_entry_per_pass(
        daten, window, kind, language, threads, with_run):
    """AE-4, core: ``window_seconds=None`` is ONE decode call over the whole
    array, otherwise exactly one per ``_fw_windows`` window -- and each pass
    lies in exactly ONE ``run(step)``.

    The pieces tile the audio without gaps: laid end-to-end they reproduce
    exactly the input array. This is the state predicate alongside the
    reference implementation.
    """
    duration, seed = daten
    samples = _recording(duration * SR // 10, seed)
    recognizer = _Recognizer(seed, kind)
    run = _Run(recognizer)
    expected_windows = _windows(samples, window)

    segments = T.transcribe_parakeet(
        samples, PATHS, language=language, num_threads=threads,
        pipeline=recognizer, window_seconds=window,
        run=run if with_run else None)

    assert len(recognizer.calls) == len(expected_windows), (
        len(recognizer.calls), len(expected_windows))
    assert [len(c.samples) for c in recognizer.calls] == [
        hi - lo for lo, hi in expected_windows]
    assert np.array_equal(np.concatenate([c.samples for c in recognizer.calls]),
                          samples)
    for call in recognizer.calls:
        assert call.sample_rate == SR, call.sample_rate
    if window is None:
        assert len(recognizer.calls) == 1, len(recognizer.calls)
        assert np.array_equal(recognizer.calls[0].samples, samples)
    else:
        assert max(hi - lo for lo, hi in expected_windows) <= window * SR

    if with_run:
        assert run.decoded == [1] * len(expected_windows), run.decoded
    _check_segments(segments, _expected(recognizer, expected_windows))


@given(daten=daten, kind=st.sampled_from(KINDS),
       language=st.sampled_from(LANGUAGES))
def test_meeting_windows_are_the_fw_windows(daten, kind, language):
    """'Meetings with Parakeet run in ``_fw_windows`` windows of
    ``FW_WINDOW_SECONDS``' -- the default of ``window_seconds`` IS this
    window, without the caller naming it."""
    duration, seed = daten
    samples = _recording(duration * SR // 10, seed)
    recognizer = _Recognizer(seed, kind)
    expected_windows = T._fw_windows(samples, T.FW_WINDOW_SECONDS)
    progress = []

    T.transcribe_parakeet(samples, PATHS, language=language,
                          pipeline=recognizer,
                          on_block=lambda d, g: progress.append((d, g)))

    assert [len(c.samples) for c in recognizer.calls] == [
        hi - lo for lo, hi in expected_windows]
    assert progress[0] == (0, len(expected_windows))
    assert progress[-1] == (len(expected_windows), len(expected_windows))
    assert len(progress) == len(expected_windows) + 1, progress
    assert [d for d, _ in progress] == sorted(d for d, _ in progress)
    assert {g for _, g in progress} == {len(expected_windows)}


# --- AE-4: the threshold ---------------------------------------------------------

@given(length=st.integers(0, THRESHOLD - 1), kind=st.sampled_from(KINDS),
       language=st.sampled_from(LANGUAGES), window=st.sampled_from(WINDOWS),
       threads=st.integers(1, 32), seed=st.integers(0, 2 ** 24))
@example(length=0, kind="voll", language="de", window=None, threads=4, seed=1)
@example(length=THRESHOLD - 1, kind="voll", language="de", window=None,
         threads=4, seed=1)
def test_under_hundred_milliseconds_no_decode_call(length, kind, language,
                                                   window, threads, seed):
    """'Inputs under 100 ms (``sample_rate // 10`` samples) yield ``[]`` even
    for Parakeet, without a decode call' -- and without a queue entry.

    The same threshold as ``transcribe_faster_whisper``: the chunker emits
    blocks of pure silence, and the 'under 100 ms' counter in
    ``stream_sim.py`` must mean the same for both engines.
    """
    samples = _recording(length, seed)
    recognizer = _Recognizer(seed, kind)
    run = _Run(recognizer)

    segments = T.transcribe_parakeet(
        samples, PATHS, language=language, num_threads=threads,
        pipeline=recognizer, window_seconds=window, run=run)

    assert segments == []
    assert recognizer.calls == [], recognizer.calls
    assert recognizer.streams == [], recognizer.streams
    assert run.decoded == [], run.decoded


@given(kind=st.sampled_from(KINDS), language=st.sampled_from(LANGUAGES),
       seed=st.integers(0, 2 ** 24), extra=st.integers(0, 4000))
def test_exactly_at_threshold_decodes(kind, language, seed, extra):
    """The boundary is at ``sample_rate // 10``: from there the decode call
    fires. Otherwise the test above would only prove that nothing is ever
    decoded."""
    samples = _recording(THRESHOLD + extra, seed)
    recognizer = _Recognizer(seed, kind)
    run = _Run(recognizer)

    T.transcribe_parakeet(samples, PATHS, language=language, pipeline=recognizer,
                          window_seconds=None, run=run)

    assert len(recognizer.calls) == 1, recognizer.calls
    assert run.decoded == [1], run.decoded


# --- AE-4: the seam ----------------------------------------------------------------

@given(daten=daten, window=st.sampled_from(WINDOWS), kind=st.sampled_from(KINDS),
       language=st.sampled_from(LANGUAGES), threads=st.integers(1, 32))
def test_language_does_not_reach_the_decode_call(daten, window, kind, language,
                                                 threads):
    """'``language`` is not evaluated for Parakeet': sherpa's
    Transducer API has no language parameter, and the value must not appear
    anywhere in the decode call.

    The stub accepts ``accept_waveform`` only as (sample_rate, samples) --
    a third value would be a different call and fail here.
    """
    duration, seed = daten
    samples = _recording(duration * SR // 10, seed)
    recognizer = _Recognizer(seed, kind)

    T.transcribe_parakeet(samples, PATHS, language=language, num_threads=threads,
                          pipeline=recognizer, window_seconds=window)

    assert recognizer.calls
    for call in recognizer.calls:
        assert call.sample_rate == SR, call.sample_rate
    for stream in recognizer.streams:
        assert stream.sample_rate == SR, stream.sample_rate
    del threads     # with a pipeline it reaches neither loader nor decoder


@given(daten=daten, window=st.sampled_from(WINDOWS), kind=st.sampled_from(KINDS),
       pair=st.lists(st.tuples(st.sampled_from(LANGUAGES), st.integers(1, 32)),
                     min_size=2, max_size=3))
@example(daten=(3000, 9), window=T.FW_WINDOW_SECONDS, kind="voll",
         pair=[("de", 4), ("en", 8)])
def test_two_languages_and_thread_counts_give_same_log_records(daten, window,
                                                               kind, pair):
    """The differential half of AE-4: same audio, different languages and
    thread counts -- call-for-call the same decode log records and the same
    segment list."""
    duration, seed = daten
    samples = _recording(duration * SR // 10, seed)
    log_records_list, outputs = [], []
    for language, threads in pair:
        recognizer = _Recognizer(seed, kind)
        segments = T.transcribe_parakeet(
            samples, PATHS, language=language, num_threads=threads,
            pipeline=recognizer, window_seconds=window)
        log_records_list.append(_log_records(recognizer))
        outputs.append([(s.start, s.end, s.text) for s in segments])
    for log_records in log_records_list[1:]:
        assert _same_log_records(log_records, log_records_list[0])
    for output in outputs[1:]:
        assert output == outputs[0]


@given(daten=daten, kind=st.sampled_from(KINDS),
       language=st.sampled_from(LANGUAGES), threads=st.integers(1, 32))
def test_without_pipeline_the_step_builds_recognizer_via_loader(
        daten, kind, language, threads):
    """``pipeline is None`` -> ``_build_recognizer(models, num_threads)``,
    exactly once, and only ``num_threads`` reaches it.

    Neither ``language`` nor a device nor a ``compute_type`` appear in this
    call: the startup configuration reaches exclusively ``num_threads``
    (AE-4). The server always passes a ``pipeline`` in production; the
    fallback is the pattern of ``transcribe_faster_whisper``.
    """
    duration, seed = daten
    samples = _recording(max(duration, 2) * SR // 10, seed)
    recognizer = _Recognizer(seed, kind)
    loader = _RecognizerLoader(recognizer)

    with _patched(T, "_build_recognizer", loader):
        T.transcribe_parakeet(samples, PATHS, language=language,
                              num_threads=threads, window_seconds=None)

    assert len(loader.calls) == 1, loader.calls
    args, kwargs = loader.calls[0]
    seen = dict(zip(("models", "num_threads"), args))
    seen.update(kwargs)
    assert set(seen) == {"models", "num_threads"}, (args, kwargs)
    assert seen["models"] is PATHS
    assert seen["num_threads"] == threads
    assert language not in {v for v in seen.values() if isinstance(v, str)}
    assert len(recognizer.calls) == 1, recognizer.calls


@given(daten=daten, kind=st.sampled_from(KINDS), window=st.sampled_from(WINDOWS))
def test_with_pipeline_no_loader_is_called(daten, kind, window):
    """If a ``pipeline`` is present, it IS the instance: no second loader
    call, no second Recognizer. This is the module side of 'on the single
    Recognizer instance built at startup'."""
    duration, seed = daten
    samples = _recording(duration * SR // 10, seed)
    recognizer = _Recognizer(seed, kind)
    loader = _RecognizerLoader(_Recognizer(seed + 1, kind))

    with _patched(T, "_build_recognizer", loader):
        T.transcribe_parakeet(samples, PATHS, pipeline=recognizer,
                              window_seconds=window)

    assert loader.calls == [], loader.calls
    assert recognizer.calls


@given(daten=daten, kind=st.sampled_from(KINDS), window=st.sampled_from(WINDOWS))
def test_each_pass_has_its_own_stream(daten, kind, window):
    """A pass is ``create_stream`` -> ``accept_waveform`` ->
    ``decode_stream`` -> ``result``: per window exactly one fresh stream,
    fed exactly once. A reused stream would carry the context of the
    previous window forward."""
    duration, seed = daten
    samples = _recording(duration * SR // 10, seed)
    recognizer = _Recognizer(seed, kind)

    T.transcribe_parakeet(samples, PATHS, pipeline=recognizer,
                          window_seconds=window)

    assert len(recognizer.streams) == len(recognizer.calls)
    assert len({id(s) for s in recognizer.streams}) == len(recognizer.streams)
    for stream in recognizer.streams:
        assert stream.done, "a stream was created but never decoded"


@given(daten=daten, kind=st.sampled_from(KINDS), window=st.sampled_from(WINDOWS),
       language=st.sampled_from(LANGUAGES))
def test_progress_reports_only_strings(daten, kind, window, language):
    """``progress`` belongs to the keyword signature of the step contract
    and receives text, nothing else."""
    duration, seed = daten
    samples = _recording(duration * SR // 10, seed)
    recognizer = _Recognizer(seed, kind)
    messages = []

    T.transcribe_parakeet(samples, PATHS, language=language,
                          pipeline=recognizer,
                          window_seconds=window, progress=messages.append)

    assert all(isinstance(m, str) for m in messages), messages


# --- Contract: the step contract ---------------------------------------------------

def test_contract_keyword_signature_like_faster_whisper():
    """'Keyword signature like ``transcribe_faster_whisper`` (step contract)':
    the server calls every step with ``language=``, ``num_threads=``,
    ``pipeline=``, ``window_seconds=``, ``run=`` and in meetings
    ``on_block=``."""
    signature = inspect.signature(T.transcribe_parakeet)
    assert list(signature.parameters) == [
        "samples", "models", "language", "num_threads", "progress", "on_block",
        "pipeline", "window_seconds", "run"]
    for name, parameter in signature.parameters.items():
        assert parameter.kind is not inspect.Parameter.POSITIONAL_ONLY, name
    assert signature.parameters["language"].default == "de"
    assert signature.parameters["num_threads"].default == 4
    assert signature.parameters["window_seconds"].default == T.FW_WINDOW_SECONDS
    for name in ("progress", "on_block", "pipeline", "run"):
        assert signature.parameters[name].default is None, name

    fw = inspect.signature(T.transcribe_faster_whisper)
    for name in ("samples", "models", "language", "num_threads", "progress",
                 "on_block", "pipeline", "window_seconds", "run"):
        assert name in fw.parameters, name
        assert signature.parameters[name].default == fw.parameters[name].default, name


def test_contract_the_constants_ae4_mentions():
    """AE-4 names model, window, gap and threshold; these are the values
    from the interface contract."""
    assert T.PARAKEET_MODEL == "parakeet-tdt-0.6b-v3-int8"
    assert T.FW_MODEL == "large-v3-turbo"
    assert T.FW_WINDOW_SECONDS == 120.0
    assert T.GAP_THRESHOLD_SECONDS == 0.7
    assert audio.TARGET_SAMPLE_RATE == 16000
    assert T.FW_WINDOW_SECONDS < T.BLOCK_MAX_SECONDS


# --- Requirement examples -----------------------------------------------------------

def test_example_one_block_one_pass():
    """'Every block of the chunker and every file dictation goes through ONE
    ``_decode_block`` pass, one queue entry per step.'

    WHY one pass: the RTF ~0.15 measured on 2026-09-28 was measured for
    blocks in sequence, and micro-fragments cost speech recognition and
    numbers.
    """
    samples = _recording(28 * SR, 4)          # a chunker block, 28 s
    recognizer = _Recognizer(4, "voll")
    run = _Run(recognizer)

    T.transcribe_parakeet(samples, PATHS, language="de", pipeline=recognizer,
                          window_seconds=None, run=run)

    assert len(recognizer.calls) == 1
    assert np.array_equal(recognizer.calls[0].samples, samples)
    assert run.decoded == [1]


def test_example_under_hundred_milliseconds_gives_empty():
    """'Inputs under 100 ms (``sample_rate // 10`` samples) yield ``[]`` even
    for Parakeet, without a decode call -- the same threshold as
    ``transcribe_faster_whisper``.' """
    short = np.zeros(SR // 10 - 1, dtype=np.float32)
    recognizer = _Recognizer(0, "voll")

    assert T.transcribe_parakeet(short, PATHS, pipeline=recognizer,
                                 window_seconds=None) == []
    assert recognizer.calls == []
    # Counter-check at the boundary: one more sample gets decoded.
    long = np.zeros(SR // 10, dtype=np.float32)
    T.transcribe_parakeet(long, PATHS, pipeline=recognizer, window_seconds=None)
    assert len(recognizer.calls) == 1


def test_example_language_does_not_reach_decoder():
    """'``language`` is not evaluated for Parakeet: v3 detects the language
    itself, and sherpa's Transducer API has no language parameter. [...] the
    value reaches neither loader nor decoder.' """
    samples = _recording(40 * SR, 6)
    log_records_list, texts = [], []
    for language in ("de", "en", "zh"):
        recognizer = _Recognizer(6, "voll")
        segments = T.transcribe_parakeet(samples, PATHS, language=language,
                                         pipeline=recognizer,
                                         window_seconds=None)
        log_records_list.append(_log_records(recognizer))
        texts.append(" ".join(s.text for s in segments))
    assert _same_log_records(log_records_list[0], log_records_list[1])
    assert _same_log_records(log_records_list[0], log_records_list[2])
    assert len(set(texts)) == 1, texts


def test_example_meetings_run_in_fw_window_seconds_windows():
    """'Meetings with Parakeet run in ``_fw_windows`` windows of
    ``FW_WINDOW_SECONDS`` (120 s < ``BLOCK_MAX_SECONDS`` 180 s, the ONNX
    export breaks beyond ~5 min) with meeting priority -- allowed, not a
    goal, no WER commitment.' The priority is in tests/test_server_engine.py."""
    samples = _recording(310 * SR, 8)         # longer than two windows
    recognizer = _Recognizer(8, "voll")
    run = _Run(recognizer)
    expected_windows = T._fw_windows(samples, T.FW_WINDOW_SECONDS)

    T.transcribe_parakeet(samples, PATHS, language="de", pipeline=recognizer,
                          run=run)

    assert len(expected_windows) >= 3, expected_windows
    assert [len(c.samples) for c in recognizer.calls] == [
        hi - lo for lo, hi in expected_windows]
    assert max(len(c.samples) for c in recognizer.calls) <= \
        T.FW_WINDOW_SECONDS * SR
    assert run.decoded == [1] * len(expected_windows)
