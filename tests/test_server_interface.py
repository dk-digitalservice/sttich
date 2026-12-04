# covers: SA-1, SA-2, SA-3
"""Tests for the HTTP interface in sttich/server.py (docs/architecture/server-api.md).

Three invariants, three oracles:

- SA-1, differential: the same engine stub state, the same segment list, the
  same ``response_format`` -- and the response of ``POST /v1/audio/stream``
  equals the status code, media type and body of ``POST /v1/audio/transcriptions``.
  So that ``duration`` is comparable too, the stream body has exactly the
  audio length of the file; the only allowed difference left is
  ``processing_seconds``. Unknown formats are explicitly included: the error
  must be the same on both paths as well.
- SA-2, state predicate: the limits 413 (more than STREAM_MAX_AUDIO_SECONDS of
  audio), 400 (odd byte count) and 400 (unknown format) against a REAL
  ``stream.StreamSession`` with a small sample rate -- so the 30-minute limit
  trips with a few kilobytes instead of 57.6 MB, and "cancelled" is a real
  ``Future.cancel()`` on real futures, not the promise of a stub.
  ``finish()`` raises on these paths: if it is called, the test goes red
  instead of hanging.
- SA-3, state predicate: ``/health`` names exactly five fields, and ``device``
  is the device on which the model computes -- read from a REAL ``Engine``,
  which is built through its three seams (loader, model paths, VAD factory)
  without network, without model cache and without a real VAD.

Requests are driven through the FastAPI ``TestClient`` in-process, with a stub
instead of a model and never against port 9001 (docs/architecture/testing.md,
"Test hygiene"). What the TestClient cannot express -- 408 after a real gap,
499 on abort, blocks already in the queue before the end of the body --,
remains scaffolding (transport rule in testing.md); this file claims none of
that.

The generators cross: segment list (count, times, text up to the empty
segment) x response_format (the three valid and arbitrary invalid) x
language x audio length x boundary case (audio, half sample, format) x
sample rate and block length of the session (i.e. the number of blocks to
cancel) x excess over the limit x start configuration (requested and resolved
device, compute_type, threads) x job states x length of the GPU queue.

Umlauts are written as ae/oe/ue like in the rest of the test suite, also in
the verbatim examples.
"""

import contextlib
from collections import namedtuple
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from sttich import audio, models, server, stream
from sttich import transcribe as T

pytest.importorskip("fastapi")   # the "server" extra
pytest.importorskip("httpx")     # the "dev" dependency group

SR = audio.TARGET_SAMPLE_RATE
FORMATS = ("json", "text", "verbose_json")
LANGUAGES = ("de", "en", "fr", "nl", "zh")
VERBOSE_FIELDS = {"task", "language", "duration", "text", "segments",
                  "processing_seconds"}
HEALTH_FIELDS = {"status", "model", "device", "gpu_queue", "jobs_active"}


# --- Tools -------------------------------------------------------------------

@contextlib.contextmanager
def _patched(obj, name, value):
    """``setattr`` with rollback.

    Not pytest's ``monkeypatch``: it is function-scoped and does not get along
    with ``@given`` (HealthCheck.function_scoped_fixture).
    """
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


class _Switch:
    """A pointer to the engine of the example.

    ``create_app`` binds the engine once; so that not every example builds its
    own app and its own TestClient (measured: building costs more than the
    request), the app sees this switch and every example flips it. For the
    endpoint that is the same seam: it only accesses attributes.
    """

    def __init__(self):
        self.target = None

    def __getattr__(self, name):
        return getattr(self.target, name)


_SWITCH = _Switch()
_BUILT = []


def _client(engine):
    """TestClient through ``create_app`` -- in-process, stub instead of model,
    never against port 9001 (testing.md)."""
    _SWITCH.target = engine          # first: ``create_app`` may read the engine
    if not _BUILT:
        from fastapi.testclient import TestClient
        _BUILT.append(TestClient(server.create_app(_SWITCH)))
    return _BUILT[0]


def _without(body, field):
    return {k: v for k, v in body.items() if k != field}


# --- Stubs of the engine side --------------------------------------------------

class _EngineStub:
    """Exactly the six points that ``create_app`` uses."""

    def __init__(self, device="cpu", segments=(), session=None, pending=0):
        self.device = device
        self.jobs = {}
        self.gpu = SimpleNamespace(pending=lambda: pending)
        self.sessions = []
        self.dictations = []
        self._segments = list(segments)
        self._session = session

    def dictate(self, samples, language):
        self.dictations.append((len(samples), language))
        return list(self._segments)

    def new_stream_session(self, language):
        self.sessions.append(language)
        assert self._session is not None, "this test did not want a session"
        return self._session

    def submit_job(self, job, audio_path):
        raise AssertionError("this file creates no meeting jobs")


class _SessionStub:
    """The five points that the stream endpoint uses from the session.

    ``audio_seconds`` is GIVEN (the audio length of the body, server-api.md)
    and not derived from the endpoint -- otherwise SA-1 would check its own
    calculation.
    """

    def __init__(self, segments, audio_seconds):
        self._segments = list(segments)
        self.audio_seconds = float(audio_seconds)
        self.bytes_fed = 0
        self.finished = 0
        self.aborts = 0

    def feed(self, data):
        self.bytes_fed += len(data)

    def finish(self):
        self.finished += 1
        return list(self._segments)

    def abort(self):
        self.aborts += 1


# --- Stubs of the model side (for a REAL Engine) -------------------------------

class _Forbidden:
    """Every attribute access is an error: this way it is noticed when startup
    with passed-in paths reaches the network or the model cache after all."""

    def __init__(self, what):
        self._what = what

    def __getattr__(self, name):
        raise AssertionError(
            f"startup touched {self._what}.{name}; with passed-in paths it "
            "must use neither the network nor the cache")


class _Pipeline:
    """Stub of the faster-whisper pipeline: ``transcribe`` and the chain
    ``model.model.device``, the server uses nothing more."""

    def __init__(self, device, fw_segments=()):
        self.model = SimpleNamespace(model=SimpleNamespace(device=device))
        self.calls = []
        self._fw_segments = list(fw_segments)

    def transcribe(self, samples, **kw):
        self.calls.append(dict(kw))
        return iter(self._fw_segments), None


class _Vad:
    """Stub of the sherpa Silero VAD: the five points of the chunker, silent
    (no speech region) -- where it cuts is a matter for docs/architecture/chunking.md."""

    def __init__(self, window_size=512):
        self.config = SimpleNamespace(
            silero_vad=SimpleNamespace(window_size=int(window_size)))
        self.fed = 0

    def accept_waveform(self, samples):
        window = self.config.silero_vad.window_size
        assert len(samples) == window, f"VAD gets {len(samples)} instead of {window}"
        self.fed += window

    def empty(self):
        return True

    @property
    def front(self):
        raise AssertionError("front without a reported region")

    def pop(self):
        raise AssertionError("pop without a reported region")


class _Gpu:
    """Stub of the GPU queue: computes every step immediately in the caller,
    without a thread, and reports a given length."""

    def __init__(self, pending=0):
        self.priorities = []
        self._pending = int(pending)

    def submit(self, priority, fn):
        self.priorities.append(priority)
        fut = Future()
        try:
            fut.set_result(fn())
        except BaseException as exc:
            fut.set_exception(exc)
        return fut

    def pending(self):
        return self._pending


_Setup = namedtuple("_Setup", "engine pipeline paths gpu")
_Start = namedtuple("_Start", "device compute_type threads resolved")

starts = st.builds(
    _Start,
    device=st.sampled_from(("auto", "cuda", "cpu")),
    compute_type=st.sampled_from(("int8", "float32", "float16")),
    threads=st.integers(min_value=1, max_value=32),
    resolved=st.sampled_from(("cpu", "cuda", "cuda:0")),
)


@contextlib.contextmanager
def _engine(start, *, pending=0, fw_segments=()):
    """A REAL ``Engine`` through its three seams: no network, no cache, no
    model, no real VAD, no thread."""
    pipeline = _Pipeline(start.resolved, fw_segments)
    paths = models.ModelPaths(vad="vad-stub.onnx", embedding="emb-stub.onnx")
    gpu = _Gpu(pending)
    with _patched(server, "GpuQueue", lambda: gpu), \
            _patched(server, "models", _Forbidden("models")):
        engine = server.Engine(start.compute_type, start.threads, start.device,
                              loader=lambda **kw: pipeline, paths=paths,
                              vad_factory=lambda path, threads: _Vad())
        yield _Setup(engine, pipeline, paths, gpu)


# --- A real session, computed small (SA-2) -------------------------------------

class _FinishForbidden(RuntimeError):
    """``finish()`` ran on an error path (server-api.md: it waits for the
    futures and is NEVER called there)."""


class _Session(stream.StreamSession):
    """Real ``StreamSession`` with a small sample rate.

    So the 30-minute limit trips with a few kilobytes instead of 57.6 MB, and
    the blocks that the error path must cancel are real futures. ``finish()``
    raises as long as it is not explicitly allowed: an endpoint that calls it
    on an error path makes the test red instead of letting it hang.
    """

    def __init__(self, chunker, submit, *, sample_rate, finish_allowed=False):
        super().__init__(chunker, submit, sample_rate=sample_rate)
        self.finish_called = 0
        self._finish_allowed = finish_allowed

    def finish(self):
        self.finish_called += 1
        if not self._finish_allowed:
            raise _FinishForbidden("finish() on an error path (SA-2)")
        return super().finish()


class _Blocks:
    """Stub of the queue as the seam of the session: one future per block.

    ``run=False`` leaves every future untouched -- only then is it visible
    whether the error path cancelled it (``cancel()`` only hits what has not
    started yet, server-api.md "Cancelled does not mean gone").
    """

    def __init__(self, run=False):
        self.futures = []
        self._run = run

    def __call__(self, samples):
        fut = Future()
        if self._run:
            fut.set_result([])
        self.futures.append(fut)
        return fut


def _small_session(*, srate, block_seconds, run=False, finish_allowed=False):
    blocks = _Blocks(run)
    chunker = stream.Chunker(_Vad(256), block_seconds=block_seconds, sample_rate=srate)
    session = _Session(chunker, blocks, sample_rate=srate,
                       finish_allowed=finish_allowed)
    return session, blocks


# --- Generators ----------------------------------------------------------------

texts = st.text(alphabet=st.characters(exclude_categories=("Cs",)), max_size=20)
segment_lists = st.lists(
    st.builds(T.TranscriptSegment,
              start=st.floats(0, 3600, allow_nan=False, allow_infinity=False),
              end=st.floats(0, 3600, allow_nan=False, allow_infinity=False),
              text=texts),
    max_size=6)
# The EMPTY value stays out, and for a transport reason, not because it is
# unimportant: an empty multipart field arrives at the file endpoint
# differently from an empty query field at the stream (measured 2026-09-27:
# the file answers with its default json, the stream with 400). That is a
# difference of the two transports, not of the two answers -- SA-1 compares
# answers.
invalid_formats = st.from_regex(r"[a-zA-Z0-9_.-]{1,8}", fullmatch=True).filter(
    lambda s: s not in FORMATS)
all_formats = st.sampled_from(FORMATS) | invalid_formats


# --- SA-1 ----------------------------------------------------------------------

@given(segments=segment_lists, fmt=all_formats, language=st.sampled_from(LANGUAGES),
       samples=st.integers(0, 96000))
def test_stream_responds_like_the_file_endpoint(segments, fmt, language, samples):
    """SA-1: same status code, same media type, same body -- only
    ``processing_seconds`` may differ.

    The file endpoint gets its samples from a seam instead of from ffmpeg:
    the response is checked, not the decoding of a file. Both paths see the
    same segment list and the same audio length.
    """
    session = _SessionStub(segments, samples / SR)
    engine = _EngineStub(segments=segments, session=session)
    client = _client(engine)
    with _patched(server.audio, "decode",
                  lambda path: np.zeros(samples, dtype=np.float32)):
        file = client.post("/v1/audio/transcriptions",
                           files={"file": ("a.wav", b"stub")},
                           data={"language": language, "response_format": fmt})
    stream = client.post("/v1/audio/stream", content=bytes(2 * samples),
                         params={"language": language, "response_format": fmt})

    assert file.status_code == stream.status_code, (file.text, stream.text)
    assert file.headers.get("content-type") == stream.headers.get("content-type")
    if fmt == "verbose_json":
        left, right = file.json(), stream.json()
        for body in (left, right):
            assert set(body) == VERBOSE_FIELDS, body
            assert isinstance(body["processing_seconds"], (int, float))
            assert body["processing_seconds"] >= 0
            assert body["language"] == language
            assert body["duration"] == round(samples / SR, 2)
            assert [s["id"] for s in body["segments"]] == list(range(len(segments)))
            for field in body["segments"]:
                assert set(field) == {"id", "start", "end", "text"}
        assert _without(left, "processing_seconds") == _without(right, "processing_seconds")
    else:
        assert file.content == stream.content, (file.content, stream.content)

    if fmt in FORMATS:
        assert stream.status_code == 200
        assert session.bytes_fed == 2 * samples
        assert session.finished == 1
        assert session.aborts == 0
        if fmt == "json":
            assert set(stream.json()) == {"text"}
        elif fmt == "text":
            assert stream.headers["content-type"].startswith("text/plain")
    else:
        assert stream.status_code == 400
        assert set(stream.json()) == {"detail"}


# --- SA-2 ----------------------------------------------------------------------

@given(limit=st.sampled_from(("audio", "half_sample")),
       srate=st.integers(1, 4), block_seconds=st.integers(20, 300),
       excess=st.integers(1, 64), fmt=st.sampled_from(FORMATS),
       language=st.sampled_from(LANGUAGES))
def test_stream_limits_cancel_every_open_block(limit, srate, block_seconds,
                                               excess, fmt, language):
    """SA-2, first and second limit: 413 above the audio length, 400 at the
    half sample -- and after that every not-yet-started block is cancelled, no
    result delivered and ``finish()`` not run."""
    limit_value = server.STREAM_MAX_AUDIO_SECONDS * srate      # samples at the limit
    if limit == "audio":
        body = bytes(2 * (limit_value + excess))
        expected = 413
    else:
        body = bytes(2 * (limit_value - excess) + 1)
        expected = 400
    session, blocks = _small_session(srate=srate, block_seconds=block_seconds)
    engine = _EngineStub(session=session)

    response = _client(engine).post("/v1/audio/stream", content=body,
                                    params={"language": language, "response_format": fmt})

    assert response.status_code == expected, response.text
    assert set(response.json()) == {"detail"}, response.json()
    assert engine.sessions == [language]
    assert session.finish_called == 0
    assert len(blocks.futures) >= 1
    assert all(fut.cancelled() for fut in blocks.futures)
    with pytest.raises(stream.SessionAborted):
        session.feed(b"\0\0")


@given(fmt=invalid_formats, language=st.sampled_from(LANGUAGES),
       samples=st.integers(0, 4096))
def test_unknown_format_is_rejected_without_building_a_session(fmt, language,
                                                               samples):
    """SA-2, third limit: 400 before a byte is fed -- not even a session is
    created (and thus no VAD, no queue)."""
    engine = _EngineStub(session=None)
    response = _client(engine).post("/v1/audio/stream", content=bytes(2 * samples),
                                    params={"language": language, "response_format": fmt})
    assert response.status_code == 400, response.text
    assert set(response.json()) == {"detail"}
    assert engine.sessions == []


@given(srate=st.integers(1, 4), block_seconds=st.integers(20, 300),
       fmt=st.sampled_from(FORMATS), language=st.sampled_from(LANGUAGES))
def test_exactly_at_the_limit_the_stream_responds_normally(srate, block_seconds, fmt,
                                                           language):
    """The counterproof to SA-2: EXACTLY STREAM_MAX_AUDIO_SECONDS of audio is
    still allowed (the limit is "more than"), nothing is cancelled, and
    ``finish()`` runs exactly once."""
    limit_value = server.STREAM_MAX_AUDIO_SECONDS * srate
    session, blocks = _small_session(srate=srate, block_seconds=block_seconds,
                                     run=True, finish_allowed=True)
    engine = _EngineStub(session=session)

    response = _client(engine).post("/v1/audio/stream", content=bytes(2 * limit_value),
                                    params={"language": language, "response_format": fmt})

    assert response.status_code == 200, response.text
    assert session.finish_called == 1
    assert blocks.futures
    assert not any(fut.cancelled() for fut in blocks.futures)


@given(seconds=st.integers(1, 3), excess=st.integers(1, 64),
       fmt=st.sampled_from(FORMATS), language=st.sampled_from(LANGUAGES))
def test_too_large_content_length_responds_413_without_building_a_session(
        seconds, excess, fmt, language):
    """SA-2, header check: if ``Content-Length`` announces more bytes than
    STREAM_MAX_AUDIO_SECONDS of PCM s16le at 16 kHz, the stream answers 413
    before a session is created -- no VAD, no block, nothing fed."""
    limit = seconds * SR * stream.BYTES_PER_SAMPLE
    engine = _EngineStub(session=None)
    with _patched(server, "STREAM_MAX_AUDIO_SECONDS", seconds):
        response = _client(engine).post(
            "/v1/audio/stream", content=bytes(limit + excess),
            params={"language": language, "response_format": fmt})
    assert response.status_code == 413, response.text
    assert set(response.json()) == {"detail"}
    assert engine.sessions == []


@given(seconds=st.integers(1, 3), fmt=st.sampled_from(FORMATS),
       language=st.sampled_from(LANGUAGES))
def test_content_length_exactly_at_the_limit_is_read(seconds, fmt, language):
    """The counterproof to the header check: EXACTLY the limit in
    ``Content-Length`` is allowed, the session gets every byte and
    ``finish()`` runs."""
    limit = seconds * SR * stream.BYTES_PER_SAMPLE
    session = _SessionStub([], seconds)
    engine = _EngineStub(session=session)
    with _patched(server, "STREAM_MAX_AUDIO_SECONDS", seconds):
        response = _client(engine).post(
            "/v1/audio/stream", content=bytes(limit),
            params={"language": language, "response_format": fmt})
    assert response.status_code == 200, response.text
    assert session.bytes_fed == limit
    assert session.finished == 1
    assert session.aborts == 0


@given(seconds=st.integers(1, 3), excess=st.integers(1, 64),
       fmt=st.sampled_from(FORMATS), language=st.sampled_from(LANGUAGES))
def test_chunked_without_content_length_trips_only_in_the_body(seconds, excess,
                                                              fmt, language):
    """Without ``Content-Length`` (chunked) there is no header check: the
    session is created, and the limit trips as before in the body -- with
    ``abort()`` and without ``finish()``."""
    limit = seconds * SR * stream.BYTES_PER_SAMPLE
    session = _SessionStub([], seconds + 1)   # already above the limit
    engine = _EngineStub(session=session)

    def body():
        yield bytes(limit + excess)

    with _patched(server, "STREAM_MAX_AUDIO_SECONDS", seconds):
        response = _client(engine).post(
            "/v1/audio/stream", content=body(),
            params={"language": language, "response_format": fmt})
    assert response.status_code == 413, response.text
    assert engine.sessions == [language]
    assert session.aborts == 1
    assert session.finished == 0


def test_openapi_names_the_error_codes_of_the_dictation_endpoints():
    """The status codes from server-api.md are also in the OpenAPI schema --
    as spelled-out literals, not derived from the code."""
    schema = _client(_EngineStub()).get("/openapi.json").json()
    stream = schema["paths"]["/v1/audio/stream"]["post"]["responses"]
    file = schema["paths"]["/v1/audio/transcriptions"]["post"]["responses"]
    assert {"200", "400", "408", "413", "499"} <= set(stream), set(stream)
    assert {"200", "400"} <= set(file), set(file)


# --- SA-3 ----------------------------------------------------------------------

@given(start=starts, pending=st.integers(0, 50),
       states=st.lists(st.sampled_from(("queued", "running", "done", "error")),
                       max_size=6))
def test_health_names_exactly_five_fields_and_the_device_of_the_model(start, pending,
                                                                      states):
    """SA-3: for EVERY start configuration 200 with exactly five fields, and
    ``device`` is what the loaded pipeline names as device -- not what the
    switch requested."""
    with _engine(start, pending=pending) as setup:
        for nr, status in enumerate(states):
            setup.engine.jobs[f"j{nr}"] = server.Job(
                id=f"j{nr}", filename="a.m4a", speakers=None,
                meeting_date="2026-09-27", prefix="", language="de", status=status)
        response = _client(setup.engine).get("/health")
        body = response.json()
        assert response.status_code == 200
        assert set(body) == HEALTH_FIELDS, body
        assert body["status"] == "ok"
        assert body["model"] == T.FW_MODEL
        assert body["device"] == start.resolved
        assert body["device"] == setup.pipeline.model.model.device
        assert body["gpu_queue"] == pending
        assert body["jobs_active"] == sum(1 for s in states
                                          if s in ("queued", "running"))


# --- The requester's examples ---------------------------------------------------

def test_example_laptop_health_says_device_cpu():
    """"Laptop, step (1) of the limit: ``python -m sttich.server --device cpu
    --host 127.0.0.1 --port 9001 --threads <cores>`` -> ``GET /health`` must
    say ``"device": "cpu"``." """
    args = server._build_parser().parse_args(
        ["--device", "cpu", "--host", "127.0.0.1", "--port", "9001", "--threads", "8"])
    start = _Start(args.device, args.compute_type, args.threads, "cpu")
    with _engine(start) as setup:
        body = _client(setup.engine).get("/health").json()
    assert body["device"] == "cpu"
    assert set(body) == HEALTH_FIELDS


def test_example_the_client_only_swaps_the_address():
    """"The client only swaps the address: the same ``POST
    /v1/audio/stream?language=de`` against ``http://127.0.0.1:9001`` instead
    of ``http://192.0.2.10:9001`` gives the same answer in the same format --
    ``device`` in /health is the ONLY difference a client can see."

    Driven with a REAL engine, a real session and a real chunker; only model,
    VAD and queue are stubs.
    """
    fw = [SimpleNamespace(start=0.0, end=1.0, text="Hallo", words=None)]
    body = bytes(2 * 30 * SR)          # 30 s of silence, two blocks
    answers, healths = [], []
    for start in (_Start("auto", "int8", 8, "cuda"), _Start("cpu", "int8", 8, "cpu")):
        with _engine(start, fw_segments=fw) as setup:
            client = _client(setup.engine)
            answers.append(client.post("/v1/audio/stream", content=body,
                                       params={"language": "de",
                                               "response_format": "verbose_json"}))
            healths.append(client.get("/health").json())

    left, right = (a.json() for a in answers)
    assert [a.status_code for a in answers] == [200, 200]
    assert answers[0].headers["content-type"] == answers[1].headers["content-type"]
    assert _without(left, "processing_seconds") == _without(right, "processing_seconds")
    assert left["text"] == "Hallo Hallo"
    assert _without(healths[0], "device") == _without(healths[1], "device")
    assert (healths[0]["device"], healths[1]["device"]) == ("cuda", "cpu")


def test_example_the_limits_apply_on_a_cpu_machine_unchanged():
    """"The limits of the stream apply unchanged on a CPU-only machine: more than
    30 min of audio -> 413 [...] a half sample at the end of the body -> 400,
    and in every case the recording is discarded."

    408 and 499 remain scaffolding (transport rule testing.md). ``create_app``
    knows no device: the same answers on both setups.
    """
    limit_value = server.STREAM_MAX_AUDIO_SECONDS
    seen = {}
    for device in ("cuda", "cpu"):
        answers = []
        for body in (bytes(2 * (limit_value + 1)), bytes(2 * 100 + 1)):
            session, blocks = _small_session(srate=1, block_seconds=60)
            engine = _EngineStub(device=device, session=session)
            response = _client(engine).post("/v1/audio/stream", content=body)
            answers.append((response.status_code, response.json()))
            assert blocks.futures                    # there were blocks to cancel
            assert all(fut.cancelled() for fut in blocks.futures)
            assert session.finish_called == 0
        seen[device] = answers
    assert [code for code, _ in seen["cpu"]] == [413, 400], seen["cpu"]
    assert seen["cpu"] == seen["cuda"]
