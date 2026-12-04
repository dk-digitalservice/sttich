# because: SA-5, contract server.GPU_WORKERS, contract server.MEETING_JOBS_MAX
"""Concurrency tests for the server (docs/architecture/server-api.md,
docs/architecture/testing.md).

SA-5 -- for any load from dictations, streams and meeting jobs, submitted in
arbitrary order and overlap, the model computes at most ``GPU_WORKERS`` steps
simultaneously at any point in time and at most ``MEETING_JOBS_MAX`` meeting
jobs run simultaneously; both are module-level constants (currently 1 each),
the test sets them itself. A waiting dictation step comes before any waiting
meeting step; steps of equal priority in submission order.

The contract of the two constants (docs/architecture/server-api.md, "Two
constants for concurrency"): both ``int`` and both 1, read at CONSTRUCTION as
a module attribute -- ``server.GPU_WORKERS = 2`` BEFORE ``GpuQueue()`` resp.
``server.MEETING_JOBS_MAX = 2`` BEFORE ``Engine(...)`` takes effect, after
construction the test restores them and the built queue keeps its number.
Never bound as a default argument: ``GpuQueue()`` remains callable without
arguments, the signature of ``Engine.__init__`` stays positional.

ORACLE (docs/architecture/testing.md, "Concurrency", four rules):
1. Per SETTING exactly ONE real ``server.GpuQueue`` and ONE real job pool,
   shared by all examples of a property test and therefore built outside the
   ``@given`` function. The ``GpuQueue`` has no stop, its workers are daemon
   threads in ``get()`` -- one queue per example would be thousands of
   orphaned threads under ``HYPOTHESIS_PROFILE=strength``. A queue stub that
   computes every step immediately in the caller (the ``_Gpu`` pattern of the
   other test files) cannot show overlap in principle.
2. The STEP stub (``pipeline.transcribe``) and the JOB stub
   (``Engine._run_job``, the seam to the pool) report start and end to a log
   and hang at gates that the test opens. Observed are OVERLAP (the log counts
   how many run simultaneously and keeps the maximum) and ORDER (the sequence
   of starts), never a time. No ``sleep`` oracle.
3. Every wait carries a time limit: a hang is a red assertion and not a
   hanging gate.
4. ``_run_job`` never runs: no ffmpeg, no diarization, no model. The loader
   is a stub, the paths come in ready, ``server.models`` raises on every
   access during construction, and the VAD is a stub with exactly the five
   points from docs/architecture/chunking.md.

The REFERENCE for the number and length of meeting windows is
``transcribe._fw_windows``; the blocks of the stream are cut by the REAL
``stream.Chunker`` over the real ``StreamSession``. Everything is run
in-process, never against port 9001.

Umlauts are written as ae/oe/ue as in the rest of the test suite.
"""

import contextlib
import functools
import inspect
import pathlib
import threading
from types import SimpleNamespace

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from sttich import audio, models, server, stream
from sttich import transcribe as T

SR = audio.TARGET_SAMPLE_RATE

# Every wait carries this limit (rule 3). Generous: it is the hang
# protection, not an oracle.
TIMEOUT = 10.0

# The ONE negative probe: "one more start does NOT come". It runs only in
# the two boundary tests, never in a property test -- so it may be
# relaxed without stretching the gate. It is not an oracle either: the
# oracle is the highest overlap recorded in the log.
PROBE_SECONDS = 0.5

# Window length for the meeting steps of this test. The step contract
# takes it as ``window_seconds``; with the 120 s of production a meeting
# with two windows would need 240 s of audio (15 MB float32) per example,
# giving the assertion nothing -- SA-5 talks about the order of windows,
# not their length. Larger than ``FW_CUT_SEARCH_SECONDS`` (5 s) so that
# the cut region of ``_fw_windows`` fits into the window.
WINDOW_SECONDS = 8.0
MEETING_ONE_WINDOW = 4.0       # <= WINDOW_SECONDS -> exactly one step
MEETING_TWO_WINDOWS = 10.0     # > WINDOW_SECONDS  -> exactly two steps

# A piece of body that fills EXACTLY one block of the real chunker
# (BLOCK_SECONDS). Module-wide so the 896 kB is created once.
BLOCK_PIECE = bytes(2 * int(stream.BLOCK_SECONDS * SR))

SETTINGS = ((1, 1), (1, 2), (2, 1), (2, 2))

# The signature that must stay POSITIONAL: neither ``GPU_WORKERS`` nor
# ``MEETING_JOBS_MAX`` may land here as a default.
ENGINE_PARAMETER = [
    ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ("compute_type", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ("threads", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ("device", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ("engine", inspect.Parameter.KEYWORD_ONLY),
    ("loader", inspect.Parameter.KEYWORD_ONLY),
    ("recognizer_loader", inspect.Parameter.KEYWORD_ONLY),
    # (changed 2026-10-07: loader seam for the third engine moonshine)
    ("moonshine_loader", inspect.Parameter.KEYWORD_ONLY),
    ("paths", inspect.Parameter.KEYWORD_ONLY),
    ("vad_factory", inspect.Parameter.KEYWORD_ONLY),
]

PATHS = models.ModelPaths(
    vad="vad-stub.onnx", embedding="emb-stub.onnx",
    encoder="encoder-stub.onnx", decoder="decoder-stub.onnx",
    joiner="joiner-stub.onnx", tokens="tokens-stub.txt")


# --- Tools -------------------------------------------------------------------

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


class _Thread(threading.Thread):
    """A load thread; its error is the error of the test."""

    def __init__(self, target, name):
        super().__init__(target=self._run, name=name, daemon=True)
        self._target = target
        self.error = None

    def _run(self):
        try:
            self._target()
        except BaseException as exc:    # surface to the test, do not swallow
            self.error = exc


class Round:
    """The protocol of ONE example: starts, ends, gates, submissions.

    Events instead of a stopwatch (rule 2): every stub reports its start,
    then waits at its gate and reports its end. How long anything computes
    never comes up; what comes up is HOW MANY ran simultaneously and IN WHAT
    ORDER they started.
    """

    KINDS = ("step", "job")

    def __init__(self):
        self._b = threading.Condition()
        self.trace = []                  # ("start"|"end", kind, tag)
        self.submissions = []            # priorities in submission order
        self.errors = []
        self.threads = []
        self._registered = dict.fromkeys(self.KINDS, 0)
        self._running = dict.fromkeys(self.KINDS, 0)
        self._starts = dict.fromkeys(self.KINDS, 0)
        self._finished = dict.fromkeys(self.KINDS, 0)
        self.highest = dict.fromkeys(self.KINDS, 0)
        self._open = set()
        self._all_open = False

    # --- what the stubs report ----------------------------------------------

    def work(self, kind, tag):
        """A step or a job: report start, wait at the gate, report end."""
        with self._b:
            self._running[kind] += 1
            self._starts[kind] += 1
            self.highest[kind] = max(self.highest[kind], self._running[kind])
            self.trace.append(("start", kind, tag))
            self._b.notify_all()
        try:
            with self._b:
                freed = self._b.wait_for(
                    lambda: self._all_open or tag in self._open, TIMEOUT)
            if not freed:
                self.errors.append(
                    f"{kind} {tag!r} waiting {TIMEOUT} s for its gate")
        finally:
            with self._b:
                self._running[kind] -= 1
                self._finished[kind] += 1
                self.trace.append(("end", kind, tag))
                self._b.notify_all()

    def register(self, kind="step"):
        """BEFORE enqueuing: this entry must still go through.

        Separate from ``submitted``, for one reason that would otherwise
        silently mix examples: between ``GpuQueue.submit`` and the report
        there is a gap where nothing runs and nothing is reported --
        ``wait_done`` said "empty" there, the round would have switched, and
        the step would have run into the next example.
        """
        with self._b:
            self._registered[kind] += 1
            self._b.notify_all()

    def submitted(self, priority):
        with self._b:
            self.submissions.append(priority)
            self._b.notify_all()

    # --- Waiting, each with a time limit (rule 3) ---------------------------

    def _wait(self, predicate, timeout):
        with self._b:
            return self._b.wait_for(predicate, timeout)

    def wait_starts(self, kind, count, timeout=TIMEOUT):
        return self._wait(lambda: self._starts[kind] >= count, timeout)

    def wait_submissions(self, count, timeout=TIMEOUT):
        return self._wait(lambda: len(self.submissions) >= count, timeout)

    def wait_done(self, timeout=TIMEOUT):
        """Everything registered has gone through and nothing is running."""
        return self._wait(
            lambda: (all(self._finished[kind] >= self._registered[kind]
                         for kind in self.KINDS)
                     and not any(self._running.values())), timeout)

    # --- Gates --------------------------------------------------------------

    def open(self, *tags):
        with self._b:
            self._open.update(tags)
            self._b.notify_all()

    def open_all(self):
        with self._b:
            self._all_open = True
            self._b.notify_all()

    # --- Evaluation ---------------------------------------------------------

    @property
    def registered(self):
        with self._b:
            return dict(self._registered)

    def start_order(self, kind="step"):
        with self._b:
            return [tag for what, k, tag in self.trace
                    if what == "start" and k == kind]

    def thread(self, target, name):
        t = _Thread(target, name)
        self.threads.append(t)
        t.start()
        return t


_IDLE = Round()
_IDLE.open_all()          # during construction (warm-up) and afterwards


def _no_more(rd, kind, count):
    """Negative probe: a ``count + 1``-th start must NOT come.

    All running stubs hang at closed gates, everything else is provably
    submitted -- whoever has more workers than the constant allows picks up
    the next entry here and is caught.
    """
    assert not rd.wait_starts(kind, count + 1, PROBE_SECONDS), (
        f"{count + 1} {kind} stubs ran simultaneously, allowed were {count}; "
        f"starts: {rd.start_order(kind)}")


# --- Stubs -------------------------------------------------------------------

class _Forbidden:
    """Every attribute access is an error.

    So it is noticed when startup with passed paths reaches the network or
    the model cache.
    """

    def __init__(self, what):
        self._what = what

    def __getattr__(self, name):
        raise AssertionError(
            f"startup touched {self._what}.{name}; with passed paths it "
            "must not reach the network or the cache")


class _Loader:
    """Stub of the faster-whisper loader: returns the one pipeline."""

    def __init__(self, pipeline):
        self._pipeline = pipeline
        self.calls = []

    def __call__(self, *args, **kw):
        self.calls.append((args, dict(kw)))
        return self._pipeline


class _Pipeline:
    """Stub of the faster-whisper pipeline -- and the STEP stub.

    Exactly the two points the server uses: ``transcribe`` and the chain
    ``model.model.device``. ``transcribe`` is the work of ONE queue entry:
    it reports start and end to the log of the current round and hangs at
    its gate. ``language`` carries the tag of the submission -- the step
    contract passes it through unchanged, and so the log needs no time to
    distinguish steps.
    """

    def __init__(self, setup, device="cuda"):
        self.model = SimpleNamespace(model=SimpleNamespace(device=device))
        self._setup = setup

    def transcribe(self, chunk, **kw):
        assert isinstance(chunk, np.ndarray), type(chunk)
        assert chunk.dtype == np.float32, chunk.dtype
        self._setup.rd.work("step", kw["language"])
        return iter(()), None


class _Vad:
    """Stub of the sherpa-Silero-VAD: exactly the five points of the chunker.

    It reports NO speech region: where a block is cut is decided by
    docs/architecture/chunking.md and is fixed in tests/test_stream_chunker.py
    -- SA-5 talks about the order of blocks in the queue, not their
    boundaries.
    """

    def __init__(self, window_size=512):
        self.config = SimpleNamespace(
            silero_vad=SimpleNamespace(window_size=int(window_size)))

    def accept_waveform(self, samples):
        window = self.config.silero_vad.window_size
        assert len(samples) == window, (
            f"VAD gets {len(samples)} instead of {window}")
        assert samples.dtype == np.float32, samples.dtype

    def empty(self):
        return True

    @property
    def front(self):
        raise AssertionError("front read although the VAD reported nothing")

    def pop(self):
        raise AssertionError("pop called although the VAD reported nothing")


def _vad_factory(path, threads):
    """VAD factory stub: one VAD per session, never a model."""
    assert path == PATHS.vad, path
    assert isinstance(threads, int), type(threads)
    return _Vad()


class _Reporter:
    """Sits BEFORE the REAL queue and only reports THAT something was
    enqueued.

    Computing, sorting and concurrent pickup happen solely in
    ``server.GpuQueue`` -- the reporter holds no entry back and decides
    nothing. It gives the test the EVENTS it could otherwise only poll for:
    "the next step is now in the queue" and "with which priority".
    """

    def __init__(self, setup):
        self._setup = setup

    def submit(self, priority, fn):
        rd = self._setup.rd
        rd.register()
        future = self._setup.queue.submit(priority, fn)
        rd.submitted(priority)
        return future

    def pending(self):
        return self._setup.queue.pending()


class _JobStub:
    """The seam to the pool (``Engine._run_job``): replaces the job's work.

    No ffmpeg, no diarization, no model, no access to the path -- only
    start, gate, end.
    """

    def __init__(self, setup):
        self._setup = setup

    def __call__(self, job, audio_path):
        assert isinstance(audio_path, pathlib.Path), type(audio_path)
        self._setup.rd.work("job", job.id)


# --- One setting: one real queue, one real pool ------------------------------

class _Setup:
    """ONE setting (``GPU_WORKERS``, ``MEETING_JOBS_MAX``).

    Built is a REAL ``server.Engine`` over its seams: loader stub, ready
    paths, VAD stub. What stays real is exactly what SA-5 talks about -- the
    ``GpuQueue`` with its worker threads and the ``ThreadPoolExecutor`` of
    meeting jobs.

    The constants are set BEFORE construction and restored afterwards
    (docs/architecture/server-api.md): what the queue and the pool keep,
    they read at their CONSTRUCTION.
    """

    def __init__(self, setting):
        self.setting = setting
        self.rd = _IDLE
        pipeline = _Pipeline(self)
        self.loader = _Loader(pipeline)
        with _patched(server, "GPU_WORKERS", setting[0]), \
                _patched(server, "MEETING_JOBS_MAX", setting[1]), \
                _patched(server, "models", _Forbidden("models")):
            self.engine = server.Engine(
                paths=PATHS, loader=self.loader,
                recognizer_loader=_Forbidden("recognizer_loader"),
                vad_factory=_vad_factory)
        # Exactly ONE loader call, and it is the stub's: no model, no
        # network, no cache.
        assert len(self.loader.calls) == 1, self.loader.calls
        self.pipeline = pipeline
        # The REAL queue stays the computing one; the reporter only listens.
        self.queue = self.engine.gpu
        self.engine.gpu = _Reporter(self)
        # The seam to the pool: ``submit_job`` reads it at call time from the
        # INSTANCE, so the assignment replaces the job's work entirely.
        self.engine._run_job = _JobStub(self)
        # The step with short meeting windows; ``window_seconds=None`` from
        # ``dictate`` and ``_block_submitter`` still takes precedence (the
        # call overrides the partial).
        self.engine.transcribe_fn = functools.partial(
            T.transcribe_faster_whisper, window_seconds=WINDOW_SECONDS)


_SETUPS = {}


def _setup(setting):
    """The ONE queue and the ONE pool for this setting (rule 1)."""
    if setting not in _SETUPS:
        _SETUPS[setting] = _Setup(setting)
    return _SETUPS[setting]


@contextlib.contextmanager
def _round(setting):
    """One example on the shared setup: fresh protocol, then idle."""
    setup = _setup(setting)
    setup.engine.jobs.clear()
    rd = Round()
    setup.rd = rd
    failed = None
    try:
        yield setup, rd
    except BaseException as exc:
        failed = exc
        raise
    finally:
        rd.open_all()
        hanging = []
        for t in rd.threads:
            t.join(TIMEOUT)
            if t.is_alive():
                hanging.append(t.name)
        done = rd.wait_done()
        setup.rd = _IDLE
        if failed is None:
            assert not hanging, f"thread hangs: {hanging}"
            assert done, (
                "not everything submitted has gone through: "
                f"registered {rd.registered}, trace {rd.trace}")
            assert rd.errors == [], rd.errors
            for t in rd.threads:
                if t.error is not None:
                    raise t.error


# --- Load --------------------------------------------------------------------

def _tone(seconds):
    """Silence as a float32 array; the content is irrelevant to SA-5."""
    return np.zeros(int(seconds * SR), dtype=np.float32)


def _dictation(setup, rd, tag):
    """A file dictation: EXACTLY one step with ``PRIO_DICTATION``."""
    return rd.thread(lambda: setup.engine.dictate(_tone(1.0), tag), tag)


def _stream(setup, rd, tag):
    """A stream over the REAL session and the REAL chunker: EXACTLY one block
    (the rest block from ``finish()``), so one step with ``PRIO_DICTATION``."""
    def run():
        session = setup.engine.new_stream_session(tag)
        session.feed(bytes(2 * SR))
        session.finish()

    return rd.thread(run, tag)


def _meeting(setup, rd, tag, seconds=MEETING_ONE_WINDOW):
    """A meeting: one step with ``PRIO_MEETING`` per window from
    ``_fw_windows``.

    The second window is only submitted by the step contract once the first
    is done -- a meeting thus never occupies more than one slot at a time.
    """
    return rd.thread(
        lambda: setup.engine.transcribe_meeting(_tone(seconds), language=tag),
        tag)


def _job(setup, rd, tag):
    """A meeting job in the real pool; ``submit_job`` returns immediately."""
    task = server.Job(id=tag, filename=f"{tag}.m4a", speakers=None,
                      meeting_date="2026-10-02", prefix="", language="de")
    rd.register("job")
    setup.engine.submit_job(task, pathlib.Path(f"/nonexistent/{tag}.m4a"))
    return task


def _windows(seconds):
    """The reference for the number and length of meeting windows."""
    return T._fw_windows(_tone(seconds), WINDOW_SECONDS)


# --- The contract of the two constants ---------------------------------------

def test_contract_two_constants_at_module_level():
    """Both ``int``, both 1, module level -- like ``STREAM_MAX_AUDIO_SECONDS``."""
    assert type(server.GPU_WORKERS) is int
    assert type(server.MEETING_JOBS_MAX) is int
    assert server.GPU_WORKERS == 1
    assert server.MEETING_JOBS_MAX == 1
    assert type(server.STREAM_MAX_AUDIO_SECONDS) is int


def test_contract_gpuqueue_remains_callable_without_args():
    """``GpuQueue()`` takes no argument -- and thus binds no default either.

    The fixed test files replace it via ``lambda: gpu``,
    tests/test_server.py builds it bare.
    """
    parameter = inspect.signature(server.GpuQueue.__init__).parameters
    assert list(parameter) == ["self"]
    assert server.GpuQueue().pending() == 0


def test_contract_engine_signature_stays_positional():
    """No new parameter, in particular none of the two constants as default."""
    parameter = inspect.signature(server.Engine.__init__).parameters
    assert [(p.name, p.kind) for p in parameter.values()] == ENGINE_PARAMETER


def test_contract_gpu_workers_read_at_construction():
    """``server.GPU_WORKERS = 3`` BEFORE ``GpuQueue()`` takes effect; after
    it does not.

    A default argument would be evaluated at ``def`` time and the assignment
    would be ineffective -- exactly what should be caught here. And after
    construction the test restores the constant: the built queue keeps its
    three workers anyway.
    """
    rd = Round()
    with _patched(server, "GPU_WORKERS", 3):
        queue = server.GpuQueue()
    assert server.GPU_WORKERS == 1, "the constant is restored"
    for i in range(5):
        rd.register()
        queue.submit(
            server.PRIO_DICTATION,
            lambda i=i: rd.work("step", f"s{i}"))
    try:
        assert rd.wait_starts("step", 3), (
            "the queue did not read GPU_WORKERS = 3: only "
            f"{rd.start_order()} ran simultaneously")
        _no_more(rd, "step", 3)
    finally:
        rd.open_all()
    assert rd.wait_done()
    assert rd.highest["step"] == 3
    assert rd.errors == []


def test_contract_one_worker_stays_one_worker():
    """With ``GPU_WORKERS = 1`` never more than one step runs at a time."""
    rd = Round()
    with _patched(server, "GPU_WORKERS", 1):
        queue = server.GpuQueue()
    for i in range(3):
        rd.register()
        queue.submit(
            server.PRIO_DICTATION,
            lambda i=i: rd.work("step", f"s{i}"))
    try:
        assert rd.wait_starts("step", 1)
        _no_more(rd, "step", 1)
    finally:
        rd.open_all()
    assert rd.wait_done()
    assert rd.highest["step"] == 1
    assert rd.errors == []


# --- SA-5, first half: overlap ------------------------------------------------

def test_sa5_at_most_gpu_workers_steps_simultaneously():
    """At 1 AND at 2: more steps submitted than workers, at most workers
    compute."""
    for worker in (1, 2):
        with _round((worker, 1)) as (setup, rd):
            assert server.GPU_WORKERS == 1, "the constant is restored"
            for i in range(worker + 1):
                _dictation(setup, rd, f"d{i}")
            assert rd.wait_submissions(worker + 1)
            assert rd.wait_starts("step", worker), (
                f"GPU_WORKERS = {worker} was not read: "
                f"{rd.start_order()}")
            _no_more(rd, "step", worker)
            rd.open_all()
            assert rd.wait_done()
            assert rd.highest["step"] == worker


def test_sa5_at_most_meeting_jobs_max_jobs_simultaneously():
    """At 1 AND at 2: more jobs submitted than slots, at most slots run.

    The mutant that survived two gates is exactly here:
    ``ThreadPoolExecutor(max_workers=2)`` against
    docs/architecture/server-api.md, "Meeting jobs run one after another".
    ``_run_job`` never runs -- no ffmpeg, no diarization, no model.
    """
    for slots in (1, 2):
        with _round((1, slots)) as (setup, rd):
            assert server.MEETING_JOBS_MAX == 1, "the constant is restored"
            for i in range(slots + 1):
                _job(setup, rd, f"j{i}")
            assert rd.wait_starts("job", slots), (
                f"MEETING_JOBS_MAX = {slots} was not read: "
                f"{rd.start_order('job')}")
            _no_more(rd, "job", slots)
            rd.open_all()
            assert rd.wait_done()
            assert rd.highest["job"] == slots
            assert len(setup.engine.jobs) == slots + 1


# Load type -> (total steps, total jobs). An entry always submits exactly
# ONE entry immediately; "meeting2" the second only once the first is done
# (step contract, one run(step) per window).
LOAD = {
    "dictation": (1, 0),
    "stream": (1, 0),
    "meeting": (1, 0),
    "meeting2": (2, 0),
    "job": (0, 1),
}


def _submit(setup, rd, kind, tag):
    if kind == "dictation":
        _dictation(setup, rd, tag)
    elif kind == "stream":
        _stream(setup, rd, tag)
    elif kind == "meeting":
        _meeting(setup, rd, tag)
    elif kind == "meeting2":
        _meeting(setup, rd, tag, MEETING_TWO_WINDOWS)
    else:
        _job(setup, rd, tag)


@given(entries=st.lists(st.sampled_from(sorted(LOAD)), min_size=1, max_size=5),
       setting=st.sampled_from(SETTINGS))
def test_sa5_overlap_of_any_load_stays_under_constants(entries,
                                                       setting):
    """For ANY load from dictations, streams and meeting jobs, in any order,
    and for each of the four settings: the highest overlap is exactly the
    minimum of the constant and the possible concurrency.

    Crossed are the type of load, its order, its count and BOTH constants.
    ``==`` instead of ``<=``: that not more run is the promise; that at 2
    really 2 run is the proof that the number is a setting and not a
    coincidence.
    """
    worker, slots = setting
    steps = sum(LOAD[kind][0] for kind in entries)
    jobs = sum(LOAD[kind][1] for kind in entries)
    immediate = sum(1 for kind in entries if LOAD[kind][0])
    expected_steps = min(worker, immediate)
    expected_jobs = min(slots, jobs)
    with _round(setting) as (setup, rd):
        for i, kind in enumerate(entries):
            _submit(setup, rd, kind, f"{kind}-{i}")
        # Every step entry submits its first entry immediately; only when
        # all are in, the queue has the choice.
        assert rd.wait_submissions(immediate)
        assert rd.wait_starts("step", expected_steps)
        assert rd.wait_starts("job", expected_jobs)
        rd.open_all()
        assert rd.wait_starts("step", steps)
        assert rd.wait_starts("job", jobs)
        assert rd.highest["step"] == expected_steps
        assert rd.highest["job"] == expected_jobs
        assert set(rd.submissions) <= {server.PRIO_DICTATION, server.PRIO_MEETING}


# --- SA-5, second half: order -------------------------------------------------

ONE_STEP = ("dictation", "stream", "meeting")
PRIORITY = {"dictation": server.PRIO_DICTATION, "stream": server.PRIO_DICTATION,
            "meeting": server.PRIO_MEETING}


@given(entries=st.lists(st.sampled_from(ONE_STEP), min_size=2, max_size=6))
def test_sa5_waiting_steps_by_priority_then_submission(entries):
    """A waiting dictation comes before any waiting meeting step, and equal
    priority runs in submission order.

    A holding dictation occupies the one worker; then entry by entry ONE
    step is submitted and each submission is awaited individually, so that
    the submission order is fixed and not guessed. The oracle is the stable
    sort by priority -- the rule itself, not the code.
    """
    with _round((1, 1)) as (setup, rd):
        _dictation(setup, rd, "holder")
        assert rd.wait_starts("step", 1)
        assert rd.wait_submissions(1)

        plan = []
        for i, kind in enumerate(entries):
            tag = f"p{i}"
            if kind == "dictation":
                _dictation(setup, rd, tag)
            elif kind == "stream":
                _stream(setup, rd, tag)
            else:
                _meeting(setup, rd, tag)
            assert rd.wait_submissions(2 + i), (
                f"{kind} {tag} is not in the queue")
            plan.append((PRIORITY[kind], tag))

        assert rd.submissions == [server.PRIO_DICTATION] + [p for p, _ in plan]
        rd.open_all()
        assert rd.wait_starts("step", 1 + len(plan))

        expected = ["holder"] + [m for _, m in sorted(plan, key=lambda t: t[0])]
        assert rd.start_order() == expected


# --- The examples, verbatim ---------------------------------------------------

def test_example_meeting_holds_worker_until_stream_block_submitted():
    """docs/architecture/server-api.md, the guiding case of priority ACROSS
    THE ENDPOINT:
    ``a meeting step holds the one worker until the first stream block is
    submitted, after which that block runs before the waiting second meeting
    step``.
    """
    with _round((1, 1)) as (setup, rd):
        assert len(_windows(MEETING_TWO_WINDOWS)) == 2
        _meeting(setup, rd, "meeting", MEETING_TWO_WINDOWS)
        assert rd.wait_starts("step", 1)
        assert rd.start_order() == ["meeting"]

        session = setup.engine.new_stream_session("stream")
        session.feed(BLOCK_PIECE)          # the first block is now submitted
        assert rd.wait_submissions(2)
        assert rd.submissions == [server.PRIO_MEETING, server.PRIO_DICTATION]

        rd.open_all()
        # The second meeting window is only submitted by the step once the
        # first is done -- so wait for THREE starts, not for "empty".
        assert rd.wait_starts("step", 3)
        assert rd.start_order() == ["meeting", "stream", "meeting"]
        # The rest of the body is only enqueued by ``finish()`` -- after the
        # assertion, so it does not extend the sequence.
        rd.thread(session.finish, "stream-finish")


def test_example_dictation_squeezes_between_two_meeting_windows():
    """SA-5: ``a dictation squeezes between two meeting windows``."""
    with _round((1, 1)) as (setup, rd):
        assert len(_windows(MEETING_TWO_WINDOWS)) == 2
        _meeting(setup, rd, "meeting", MEETING_TWO_WINDOWS)
        assert rd.wait_starts("step", 1)
        _dictation(setup, rd, "dictation")
        assert rd.wait_submissions(2)

        rd.open_all()
        assert rd.wait_starts("step", 3)
        assert rd.start_order() == ["meeting", "dictation", "meeting"]


def test_example_two_dictations_interleave_blockwise():
    """SA-5: ``two dictations interleave blockwise``.

    Two streams, two blocks each from the REAL chunker, submitted A1 B1 A2
    B2 -- equal priority, so they run in exactly this order.
    """
    with _round((1, 1)) as (setup, rd):
        _dictation(setup, rd, "holder")
        assert rd.wait_starts("step", 1)

        sessions = {m: setup.engine.new_stream_session(m) for m in ("A", "B")}
        for n, tag in enumerate(("A", "B", "A", "B"), start=2):
            sessions[tag].feed(BLOCK_PIECE)
            assert rd.wait_submissions(n), f"block {tag} missing"
        assert rd.submissions == [server.PRIO_DICTATION] * 5

        rd.open_all()
        assert rd.wait_starts("step", 5)
        assert rd.start_order() == ["holder", "A", "B", "A", "B"]
        # The rest blocks are only fetched by ``finish()`` -- after the
        # assertion.
        for tag, session in sessions.items():
            rd.thread(session.finish, f"{tag}-finish")


def test_example_two_workers_priority_applies_per_pickup():
    """docs/architecture/server-api.md: ``with more than one worker the
    priority still applies per pickup from the queue``.

    Two holding dictations occupy both workers, then a meeting step waits
    and after that a dictation. Released is EXACTLY ONE holder -- the one
    pickup that becomes possible thereby takes the dictation and not the
    meeting.
    """
    with _round((2, 1)) as (setup, rd):
        for tag in ("h1", "h2"):
            _dictation(setup, rd, tag)
            assert rd.wait_starts("step", int(tag[1]))
        _meeting(setup, rd, "meeting")
        assert rd.wait_submissions(3)
        _dictation(setup, rd, "dictation")
        assert rd.wait_submissions(4)
        assert rd.submissions == [
            server.PRIO_DICTATION, server.PRIO_DICTATION,
            server.PRIO_MEETING, server.PRIO_DICTATION]

        rd.open("h1")
        assert rd.wait_starts("step", 3)
        assert rd.start_order() == ["h1", "h2", "dictation"]
        _no_more(rd, "step", 3)

        rd.open_all()
        assert rd.wait_starts("step", 4)
        assert rd.start_order() == ["h1", "h2", "dictation", "meeting"]
        assert rd.highest["step"] == 2
