# why: SA-6
"""Stub for Job-Status in sttich/server.py (server-api.md, SA-6).

One invariant, three oracle parts, all as a state predicate against an
EXPLICITLY WRITTEN expectation:

- The external view of a job names, for EVERY job and EVERY one of its
  states (``queued | running | done | error``), exactly the fields from
  server-api.md, "Fields of the Job-Status". The field names are LITERALS
  here and are NEVER read from ``Job.public``; the expected body is built
  solely from the generated fields of the job (``_expected``).
- ``created``, ``started`` and ``finished`` are ISO-8601 strings with
  second resolution in UTC, checked against the reference implementation
  from server-api.md (``datetime.fromtimestamp(ts, timezone.utc)
  .isoformat(timespec="seconds")``) -- INDEPENDENT of the server's
  timezone. Therefore the timezone is a GENERATOR AXIS (``TZ`` plus
  ``time.tzset()``), and a dedicated test drives all zones of an example
  against each other: the same string in each.
- A job whose CREATION is older than ``JOB_TTL_SECONDS`` is 404 via
  ``GET /v1/jobs`` AND ``GET /v1/jobs/{id}``; a younger one never is --
  even if it has been DONE for a long time. The clock and the limit are
  set by the test itself: ``JOB_TTL_SECONDS`` is a module constant read at
  CALL TIME, ``created`` is a field of the job. The single home of the
  rule is ``server._expire(jobs)``; it gets its own contract test so the
  limit is computed in EXACTLY ONE place.
- ``Engine.submit_job`` submits each job EXACTLY ONCE to the pool. This
  is tested against a REAL ``Engine``, which is created over its seams
  (loader, model paths, VAD factory) without network, without model cache
  and without real VAD; the pool is a fake with a log and ``_run_job`` is
  a fake that does nothing. No ffmpeg, no diarization and no model runs.

Testing is done in-process via the FastAPI ``TestClient``, with a fake
instead of a model and never against port 9001 (testing.md, "Test
Hygiene"). The engine fake can have EXACTLY the seven points that
``create_app`` uses (SA-4): every EIGHTH access -- also an
``engine._expire()`` -- is a red assurance, not a silent success.

The generators cross: state x presence of ``started`` and ``finished``
(both directions individually, also ``finished`` without ``started``) x
duration (with more decimal places than the field has) x ``audio_seconds``
(``None``, one decimal place, any number) x progress numbers x error text
x file name x the fields that do NOT belong outside (``speakers``,
``meeting_date``, ``prefix``, ``language``) x server timezone x
``JOB_TTL_SECONDS`` x age x order of jobs in the directory x number of
jobs x second read path (list vs. single query).

NO axis is ``ts == 0.0`` (1970): the suite reads timestamps truthy, and a
job from 1970 is unreachable in operation.

Umlauts are written as ae/oe/ue as in the rest of the test suite, also in
the verbatim examples.
"""

import contextlib
import os
import re
import time
from collections import Counter, namedtuple
from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sttich import models, server

pytest.importorskip("fastapi")   # Extra "server"
pytest.importorskip("httpx")     # Dependency group "dev"


# The fields of the Job-Status, verbatim from server-api.md ("Fields of
# the Job-Status"). NEVER read from Job.public -- that is the whole point
# of SA-6.
FIELDS = frozenset({
    "id", "status", "filename", "audio_seconds", "progress", "created",
    "started", "finished", "seconds", "error",
})

# Job fields that the external view does NOT name.
NOT_EXPOSED = ("speakers", "meeting_date", "prefix", "language",
               "markdown", "merged", "asr", "diarization")

STATES = ("queued", "running", "done", "error")

# Server timezones as a generator axis: west, east, one with daylight
# saving, one with a quarter-hour offset (+08:45) and UTC itself. The
# expected string is the same in each.
TIMEZONES = ("UTC", "Europe/Berlin", "Asia/Tokyo", "America/New_York",
             "Australia/Eucla")

ID_FORM = re.compile(r"^[0-9a-f]{12}$")


# --- Helpers -----------------------------------------------------------------

@contextlib.contextmanager
def _patched(obj, name, value):
    """``setattr`` with rollback.

    Not pytest's ``monkeypatch``: that one is function-scoped and does not
    play well with ``@given`` (HealthCheck.function_scoped_fixture).
    """
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def _timezone(name):
    """The timezone of the SERVER process, with rollback.

    ``datetime.fromtimestamp(ts)`` without ``tz`` reads it; that is exactly
    what the deviation named in server-api.md hangs on (local time without
    offset instead of UTC).
    """
    old = os.environ.get("TZ")
    os.environ["TZ"] = name
    time.tzset()
    try:
        yield
    finally:
        if old is None:
            del os.environ["TZ"]
        else:
            os.environ["TZ"] = old
        time.tzset()


def _iso_ref(ts):
    """Reference implementation from server-api.md, "Fields of the
    Job-Status": ISO-8601 with second resolution in UTC, ``None`` before
    the point in time."""
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


class _Seam:
    """A pointer to the engine of the example.

    ``create_app`` binds the engine once; so that not every example builds
    its own app and its own TestClient (the build costs more than the
    request), the app sees this seam and each example flips it. For the
    endpoint it is the same seam: it only accesses attributes -- and an
    access the fake does not know comes through as its error.
    """

    def __init__(self):
        self.target = None

    def __getattr__(self, name):
        return getattr(self.target, name)


_SEAM = _Seam()
_BUILT = []


def _client(engine):
    """TestClient via ``create_app`` -- in-process, fake instead of model,
    never against port 9001 (testing.md)."""
    _SEAM.target = engine        # first: ``create_app`` may read the engine
    if not _BUILT:
        from fastapi.testclient import TestClient
        _BUILT.append(TestClient(server.create_app(_SEAM)))
    return _BUILT[0]


# --- Engine-side fake --------------------------------------------------------

class _EngineFake:
    """EXACTLY the seven points that ``create_app`` uses (SA-4):
    ``model``, ``device``, ``jobs``, ``gpu.pending()``, ``dictate``,
    ``new_stream_session``, ``submit_job``.

    ``jobs`` is a real ``dict`` with real ``server.Job``. Every EIGHTH
    point is an error -- also an ``engine._expire()`` from a read path:
    the expiry rule lives at MODULE LEVEL (``server._expire``), not on the
    engine object.
    """

    model = "fake"
    device = "cpu"

    def __init__(self, jobs=None):
        self.jobs = dict(jobs or {})
        self.gpu = SimpleNamespace(pending=lambda: 0)
        self.submitted = []

    def dictate(self, samples, language):
        raise AssertionError("this fake does not dictate")

    def new_stream_session(self, language):
        raise AssertionError("this fake does not create sessions")

    def submit_job(self, job, audio_path):
        self.submitted.append((job, Path(audio_path)))
        self.jobs[job.id] = job

    def __getattr__(self, name):
        raise AssertionError(
            f"create_app used an EIGHTH engine point: {name!r} "
            "-- SA-4 names exactly seven, and the expiry rule lives at "
            "module level (server._expire)")


# --- Model-side fakes (for a REAL Engine) ------------------------------------

class _Forbidden:
    """Every attribute access is an error: this catches it if the startup
    with provided paths reaches the network or the model cache."""

    def __getattr__(self, name):
        raise AssertionError(
            f"startup touched models.{name}; with provided paths it must "
            "not reach the network or the cache")


class _Pipeline:
    """Fake of the faster-whisper pipeline: ``transcribe`` and the chain
    ``model.model.device``; the server uses nothing more."""

    def __init__(self):
        self.model = SimpleNamespace(model=SimpleNamespace(device="cpu"))

    def transcribe(self, samples, **kw):
        return iter(()), None


class _Gpu:
    """Fake of the GPU queue: computes every step immediately in the
    caller, without a thread."""

    def submit(self, priority, fn):
        fut = Future()
        fut.set_result(fn())
        return fut

    def pending(self):
        return 0


class _Pool:
    """Fake of the job pool (``Engine._job_pool``) with a log.

    It runs NOTHING: this makes it visible WHAT was submitted, and
    ``_run_job`` never runs -- no ffmpeg, no diarization, no model.
    """

    def __init__(self):
        self.log_records = []

    def submit(self, fn, *args):
        self.log_records.append((fn, args))
        fut = Future()
        fut.set_result(None)
        return fut


@contextlib.contextmanager
def _engine_with_pool():
    """A REAL ``Engine`` over its seams, with a pool fake and a work fake
    instead of ``_run_job``."""
    paths = models.ModelPaths(vad="vad-fake.onnx",
                              embedding="emb-fake.onnx")
    with _patched(server, "GpuQueue", _Gpu), \
            _patched(server, "models", _Forbidden()):
        engine = server.Engine("int8", 4, "cpu",
                               loader=lambda **kw: _Pipeline(), paths=paths,
                               vad_factory=lambda path, threads: object())
    pool = _Pool()
    ran = []
    engine._job_pool = pool
    engine._run_job = lambda job, path: ran.append(job.id)
    yield engine, pool, ran


# --- Generators --------------------------------------------------------------

_Values = namedtuple("_Values", "id status filename created start_offset duration "
                               "audio_seconds asr diarization error speakers "
                               "meeting_date prefix language")

# Timestamps: never 0.0 and within what a timestamp can be in operation.
timestamps = st.floats(min_value=1.0, max_value=4e9, allow_nan=False,
                       allow_infinity=False)
# Durations with TWO decimal places, so that the rounding of ``seconds`` to
# ONE is observable, crossed with arbitrary durations.
durations = (st.integers(0, 1_000_000).filter(lambda n: n % 10)
             .map(lambda n: n / 100)
             | st.floats(0.0, 1e6, allow_nan=False, allow_infinity=False))
texts = st.text(alphabet=st.characters(exclude_categories=("Cs",)), max_size=20)
progress = st.tuples(st.integers(0, 10_000), st.integers(0, 10_000))
error = st.none() | st.builds(
    "{}: {}".format,
    st.sampled_from(("RuntimeError", "ValueError", "AudioError", "OSError")),
    texts)
# ``audio_seconds``: None (before decoding), one decimal place (how
# _run_job sets it) and any number -- rounding happens where the field is
# set, NOT in the external view.
audio_seconds = (st.none()
                 | st.integers(0, 360_000).map(lambda n: n / 10)
                 | st.floats(0.0, 36_000.0, allow_nan=False,
                             allow_infinity=False))


@st.composite
def values(draw):
    return _Values(
        id=draw(st.from_regex(r"[0-9a-f]{12}", fullmatch=True)),
        status=draw(st.sampled_from(STATES)),
        filename=draw(texts | st.sampled_from(("a.wav", "Sitzung.mp3"))),
        created=draw(timestamps),
        start_offset=draw(st.none() | durations),
        duration=draw(st.none() | durations),
        audio_seconds=draw(audio_seconds),
        asr=draw(progress),
        diarization=draw(progress),
        error=draw(error),
        speakers=draw(st.none() | st.integers(1, 12)),
        meeting_date=draw(st.dates().map(lambda d: d.isoformat())),
        prefix=draw(texts),
        language=draw(st.sampled_from(("de", "en", "fr", "zh"))),
    )


def _times(w):
    """``created``, ``started``, ``finished`` as seconds since the epoch.

    ``finished`` without ``started`` is its own axis: the external view
    must also have an answer for that (``seconds`` is then ``None``).
    """
    started = None if w.start_offset is None else w.created + w.start_offset
    if w.duration is None:
        finished = None
    else:
        finished = (w.created if started is None else started) + w.duration
    return w.created, started, finished


def _job(w):
    created, started, finished = _times(w)
    return server.Job(
        id=w.id, filename=w.filename, speakers=w.speakers,
        meeting_date=w.meeting_date, prefix=w.prefix, language=w.language,
        status=w.status, created=created, started=started, finished=finished,
        audio_seconds=w.audio_seconds, asr=w.asr, diarization=w.diarization,
        error=w.error,
    )


def _expected(w):
    """The Job-Status, WRITTEN OUT from server-api.md ("Fields of the
    Job-Status") and built solely from the generated fields.

    Never read from ``Job.public``; the times come from the reference
    implementation, ``seconds`` from ``finished - started`` with one
    decimal place.
    """
    created, started, finished = _times(w)
    return {
        "id": w.id,
        "status": w.status,
        "filename": w.filename,
        "audio_seconds": w.audio_seconds,
        "progress": {
            "transcription": {"done": w.asr[0], "total": w.asr[1]},
            "diarization": {"done": w.diarization[0], "total": w.diarization[1]},
        },
        "created": _iso_ref(created),
        "started": _iso_ref(started),
        "finished": _iso_ref(finished),
        "seconds": (None if started is None or finished is None
                    else round(finished - started, 1)),
        "error": w.error,
    }


def _check_utc(body):
    """Every time in the external view is ISO-8601 with second resolution
    in UTC -- 25 characters, suffix ``+00:00``, offset zero."""
    for field in ("created", "started", "finished"):
        value = body[field]
        if value is None:
            continue
        assert isinstance(value, str), (field, value)
        assert len(value) == 25, (field, value)
        assert value.endswith("+00:00"), (field, value)
        assert datetime.fromisoformat(value).utcoffset() == timedelta(0), value


# --- SA-6: the fields and the times ------------------------------------------

@given(w=values(), tz=st.sampled_from(TIMEZONES))
def test_job_status_has_exactly_the_contract_fields(w, tz):
    """SA-6, first part: for every job and every state,
    ``GET /v1/jobs/{id}`` has exactly the fields from server-api.md --
    with the times in UTC and no field that belongs only inside."""
    engine = _EngineFake({w.id: _job(w)})
    with _patched(server, "JOB_TTL_SECONDS", 10 ** 12), _timezone(tz):
        response = _client(engine).get(f"/v1/jobs/{w.id}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == FIELDS, sorted(set(body) ^ FIELDS)
    for field in NOT_EXPOSED:
        assert field not in body, field
    assert body["status"] in STATES
    assert set(body["progress"]) == {"transcription", "diarization"}
    for part in body["progress"].values():
        assert set(part) == {"done", "total"}
    _check_utc(body)
    assert body == _expected(w), (body, _expected(w))


@given(w=values())
def test_times_are_utc_regardless_of_server_timezone(w):
    """SA-6, second part: the same string in EVERY server timezone.

    This is the axis where the existing code deviates (server-api.md:
    ``_iso`` wrote local time WITHOUT offset). WHY: the client does not
    know the server's timezone.
    """
    engine = _EngineFake({w.id: _job(w)})
    expected = _expected(w)
    seen = {}
    with _patched(server, "JOB_TTL_SECONDS", 10 ** 12):
        for tz in TIMEZONES:
            with _timezone(tz):
                response = _client(engine).get(f"/v1/jobs/{w.id}")
            assert response.status_code == 200, response.text
            seen[tz] = response.json()

    for tz, body in seen.items():
        _check_utc(body)
        assert body == expected, (tz, body, expected)


def test_example_from_server_api_md_job_status_fields():
    """The example from the spec, verbatim with recomputed literals.

    ``created`` 1759395304.0 is 2025-10-02 at 08:55:04 UTC;
    ``finished - started`` are 1759395312.5 - 1759395310.0 = 2.5 s, to
    one decimal place 2.5. ``JOB_TTL_SECONDS`` is set large so this case
    is independent of expiry -- what is checked here is the form, not the
    age.
    """
    job = server.Job(
        id="0a1b2c3d4e5f", filename="Sitzung.m4a", speakers=3,
        meeting_date="2025-10-02", prefix="", language="de", status="done",
        created=1759395304.0, started=1759395310.0, finished=1759395312.5,
        audio_seconds=93.4, asr=(7, 7), diarization=(12, 12), error=None,
    )
    engine = _EngineFake({job.id: job})
    with _patched(server, "JOB_TTL_SECONDS", 10 ** 12), _timezone("Asia/Tokyo"):
        response = _client(engine).get("/v1/jobs/0a1b2c3d4e5f")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "id": "0a1b2c3d4e5f",
        "status": "done",
        "filename": "Sitzung.m4a",
        "audio_seconds": 93.4,
        "progress": {
            "transcription": {"done": 7, "total": 7},
            "diarization": {"done": 12, "total": 12},
        },
        "created": "2025-10-02T08:55:04+00:00",
        "started": "2025-10-02T08:55:10+00:00",
        "finished": "2025-10-02T08:55:12+00:00",
        "seconds": 2.5,
        "error": None,
    }


# --- SA-6: the list and the second read path ---------------------------------

@st.composite
def job_lists(draw):
    """Several jobs with different ``created`` in ARBITRARY order in the
    directory: the list must show them ascending by ``created``."""
    items = draw(st.lists(values(), min_size=1, max_size=5))
    base = draw(st.floats(1.0, 3e9, allow_nan=False, allow_infinity=False))
    offset = draw(st.floats(0.5, 1e5, allow_nan=False, allow_infinity=False))
    sorted_ = [w._replace(id=f"{i:012x}", created=base + i * offset)
               for i, w in enumerate(items)]
    order = draw(st.permutations(list(range(len(sorted_)))))
    return sorted_, [sorted_[i] for i in order]


@given(jobs_list=job_lists(), tz=st.sampled_from(TIMEZONES))
def test_list_ascending_by_created_and_same_as_single(jobs_list, tz):
    """SA-6: ``GET /v1/jobs`` is the list of these objects, ascending by
    ``created`` -- and the second read path on the same job shows the same
    body (read twice also the same)."""
    sorted_, inserted = jobs_list
    engine = _EngineFake({w.id: _job(w) for w in inserted})
    with _patched(server, "JOB_TTL_SECONDS", 10 ** 12), _timezone(tz):
        client = _client(engine)
        listing = client.get("/v1/jobs")
        individual = {w.id: client.get(f"/v1/jobs/{w.id}") for w in sorted_}
        again = client.get("/v1/jobs")

    assert listing.status_code == 200, listing.text
    assert listing.json() == [_expected(w) for w in sorted_]
    assert again.json() == listing.json()
    for jid, response in individual.items():
        assert response.status_code == 200, (jid, response.text)
    for entry, w in zip(listing.json(), sorted_):
        assert individual[w.id].json() == entry


# --- SA-6: expiry -------------------------------------------------------------

@given(ttl=st.integers(60, 86_400), offset=st.floats(2.0, 50.0),
       old=values(), young=values(), tz=st.sampled_from(TIMEZONES))
def test_expired_job_is_404_on_both_read_paths(ttl, offset, old, young, tz):
    """SA-6, third part: measured at CREATION, on BOTH read paths.

    Crossed against the deviation the existing code has (server-api.md:
    expiry only triggered at submission and was measured at ``finished``):
    the too-old job has JUST become DONE, the young one became done a long
    time ago. Measuring at ``finished`` would have it exactly backwards.

    The limit itself (age == ``JOB_TTL_SECONDS``) is deliberately not an
    axis: between building the job and the request the real clock keeps
    running; an example exactly on the edge would be a coin flip, not an
    oracle.
    """
    now = time.time()
    old_job = _job(old._replace(id="a" * 12, created=now - (ttl + offset)))
    old_job.finished = now
    young_job = _job(young._replace(id="b" * 12, created=now - (ttl - offset)))
    young_job.finished = now - 10 * ttl
    engine = _EngineFake({old_job.id: old_job, young_job.id: young_job})

    with _patched(server, "JOB_TTL_SECONDS", ttl), _timezone(tz):
        client = _client(engine)
        expired = client.get(f"/v1/jobs/{old_job.id}")
        fresh = client.get(f"/v1/jobs/{young_job.id}")
        listing = client.get("/v1/jobs")
        unknown = client.get("/v1/jobs/ffffffffffff")

    assert expired.status_code == 404, expired.text
    assert set(expired.json()) == {"detail"}, expired.json()
    assert unknown.status_code == 404, unknown.text
    assert set(unknown.json()) == {"detail"}, unknown.json()
    assert fresh.status_code == 200, fresh.text
    assert fresh.json()["id"] == young_job.id
    assert listing.status_code == 200, listing.text
    assert [entry["id"] for entry in listing.json()] == [young_job.id]


@given(ttl=st.integers(60, 86_400),
       run=st.lists(st.tuples(st.sampled_from(("old", "young")),
                               st.floats(2.0, 50.0)),
                     min_size=1, max_size=6),
       template=values())
def test_expire_deletes_only_too_old_jobs_and_reads_limit_each_call(
        ttl, run, template):
    """Contract of ``server._expire(jobs) -> None``: the SINGLE home of the
    expiry rule.

    It deletes from the PASSED-IN directory every job whose ``created`` is
    older than ``JOB_TTL_SECONDS``, leaves every younger one STANDING
    (the same object) and reads the constant at EVERY call -- with a large
    limit the same collection survives, with the small one it does not.
    """
    now = time.time()
    jobs = {}
    too_old = set()
    for i, (kind, offset) in enumerate(run):
        age = ttl + offset if kind == "old" else ttl - offset
        w = template._replace(id=f"{i:012x}", created=now - age)
        jobs[w.id] = _job(w)
        if kind == "old":
            too_old.add(w.id)
    before = dict(jobs)

    with _patched(server, "JOB_TTL_SECONDS", 10 ** 12):
        assert server._expire(jobs) is None
    assert jobs == before

    with _patched(server, "JOB_TTL_SECONDS", ttl):
        assert server._expire(jobs) is None

    assert set(jobs) == set(before) - too_old
    for jid, job in jobs.items():
        assert job is before[jid]


# --- SA-6: exactly once into the pool ----------------------------------------

@given(items=st.lists(values(), min_size=1, max_size=5), ttl=st.integers(60, 86_400))
def test_submit_job_submits_each_job_exactly_once_to_pool(items, ttl):
    """SA-6, fourth part: one submission per job, with ITS path, and the
    job then lives under its id in the directory.

    The pool is a fake with a log and runs nothing; ``_run_job`` is a fake
    on the instance and never runs -- no ffmpeg, no diarization, no model.
    That ``submit_job`` cleans up expired jobs along the way must not hit
    the FRESH ones.
    """
    now = time.time()
    jobs = [_job(w._replace(id=f"{i:012x}", created=now - 1.0))
            for i, w in enumerate(items)]
    paths = [Path(f"/tmp/sttich-test-{i}.wav") for i in range(len(jobs))]

    with _engine_with_pool() as (engine, pool, ran), \
            _patched(server, "JOB_TTL_SECONDS", ttl):
        for job, path in zip(jobs, paths):
            engine.submit_job(job, path)

        assert len(pool.log_records) == len(jobs), pool.log_records
        assert Counter(args[0].id for _fn, args in pool.log_records) == Counter(
            job.id for job in jobs)
        for (fn, args), job, path in zip(pool.log_records, jobs, paths):
            assert fn == engine._run_job
            assert args == (job, path)
        assert ran == []
        for job in jobs:
            assert engine.jobs[job.id] is job


# --- SA-6: POST /v1/jobs -------------------------------------------------------

@given(name=st.sampled_from(("a.wav", "Sitzung 2025-10-02.m4a", "x.opus")),
       date=st.dates().map(lambda d: d.isoformat()),
       language=st.sampled_from(("de", "en", "fr")),
       speakers=st.integers(1, 12), prefix=st.sampled_from(("", "KW40")),
       tz=st.sampled_from(TIMEZONES))
def test_post_v1_jobs_responds_202_with_job_status(name, date, language,
                                                    speakers, prefix, tz):
    """``POST /v1/jobs`` -> 202 with the same Job-Status.

    The expected body is built from the FIELDS of the submitted job, never
    from its external view; ``created`` is the server's clock, i.e. a UTC
    string from now.
    """
    engine = _EngineFake()
    with _patched(server, "JOB_TTL_SECONDS", 10 ** 12), _timezone(tz):
        response = _client(engine).post(
            "/v1/jobs", files={"file": (name, b"fake")},
            data={"speakers": speakers, "date": date, "prefix": prefix,
                  "language": language})

    assert response.status_code == 202, response.text
    assert len(engine.submitted) == 1, engine.submitted
    job, path = engine.submitted[0]
    path.unlink(missing_ok=True)       # the pool does not run and does not clean

    body = response.json()
    assert set(body) == FIELDS, sorted(set(body) ^ FIELDS)
    _check_utc(body)
    assert ID_FORM.match(body["id"]), body["id"]
    assert body == {
        "id": job.id,
        "status": "queued",
        "filename": name,
        "audio_seconds": None,
        "progress": {
            "transcription": {"done": 0, "total": 0},
            "diarization": {"done": 0, "total": 0},
        },
        "created": _iso_ref(job.created),
        "started": None,
        "finished": None,
        "seconds": None,
        "error": None,
    }
    now = datetime.now(timezone.utc)
    assert abs((datetime.fromisoformat(body["created"]) - now)
               .total_seconds()) < 300
