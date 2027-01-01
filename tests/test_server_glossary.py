# because: SA-11, contract server.create_app, contract server._build_parser, contract server.main, contract server.Job, example
"""Tests for the glossary in the server (docs/architecture/server-api.md, SA-11,
section "Glossary").

SA-11 pins the PLACES and the ORDER, not the correctness of the
substitution: that is carried by GL-1 to GL-4 (tests/test_glossary_matching.py,
tests/test_glossary_input.py). Therefore ``G.parse_param``,
``G.merge`` and ``G.replace`` are ORACLES here and not the subject --
docs/architecture/testing.md, 2026-10-05: "tests of a FUNCTION check it
directly, tests of a PLACE may take the function as an oracle". The contract
of this file is called "the same function, here and here".

What is pinned:

1. CONTRACT: ``create_app(engine, glossary=None, candidates=None)`` (THREE
   parameters, the two switches defaulting to ``None``;
   ``candidates`` belongs to SA-19/SA-20 in tests/test_server_candidates.py),
   ``--glossary-file`` in the parser (``None`` without the switch),
   ``Job`` with ``glossary``/``glossary_file`` at the END of the field list and
   ``Job.public()`` verbatim as today -- ten fields, no glossary.
2. 400 AS THE FIRST CHECK, for all three endpoints: a broken parameter
   yields EXACTLY 400 with EXACTLY the field ``detail`` and the text
   ``f"glossary: {message}"``, and ``_save_upload`` has not run,
   ``audio.decode`` not called, ``output.derive_date`` not called, no
   ``Job`` built and neither ``dictate`` nor ``new_stream_session`` nor
   ``submit_job`` of the engine touched. Crossed with exactly the checks that
   would OTHERWISE answer first: unknown ``response_format`` (400),
   too large ``Content-Length`` (413) and broken ``date`` (400) -- in each
   of these cases the GLOSSARY message must come out, otherwise the order is
   not the one from server-api.md.
3. MISSING OR EMPTY IS NO ERROR: without the parameter and with ``?glossary=``
   every endpoint answers as always.
4. SUBSTITUTION dictation and stream: ``text`` is in all three formats
   ``replace(" ".join(segment texts).strip(), merge(param, file))``, every
   ``verbose_json`` segment ``replace(segment text, the same, log=False)``.
   The ``log=False`` is OBSERVABLE: the journal lines at the logger
   ``sttich.glossary`` are exactly those of ONE run over the whole text.
   ``processing_seconds`` does NOT include the substitution -- measured on
   a SET clock (``_Clock``), not on a stopwatch: the substitution stand-in
   pushes the clock forward by 1000 s, and the value in the
   answer stays 1.0.
5. MEETING JOB: the endpoint puts the parsed request entries into
   ``job.glossary`` and the ``create_app`` parameter into ``job.glossary_file``;
   ``Engine._run_job`` calls ``output.build_markdown`` ONCE with the
   UNSUBSTITUTED list and ``glossary=merge(job.glossary, file)`` (otherwise
   it would substitute twice) and puts the substituted segments as NEW objects
   into ``job.merged``; the file is read EXACTLY ONCE and only in the job (a
   content that is written after submission still takes effect); the
   status handling from SA-10 stays, and both read paths show the result.
6. DIFFERENTIAL, byte for byte: the same engine stand-in behind six apps --
   ``create_app(engine)`` (ONE argument), ``glossary=None``, and a
   ``FileGlossary`` on a missing, an empty and a broken file
   -- answers every request without parameter (and with empty parameter) with
   the same status code, the same media type and the same BODY. So that the
   comparison is possible byte for byte, clock, UUID and
   ``Job.created`` stand still during the comparison.
7. ``main()``: ``logging.basicConfig`` (INFO, format with ``%(name)s``) BEFORE
   everything else; WITH the switch a ``FileGlossary`` on the path and
   ``create_app(engine, glossary=g)``; WITHOUT the switch ``create_app(engine)``
   with EXACTLY ONE argument -- the stand-in has exactly one parameter, a
   second argument is a ``TypeError`` there (that is how the existing
   bars 03-08 and 04-09 call ``main()``).
8. The EXAMPLES verbatim.

HYGIENE (testing.md, "Test Hygiene"): everything in-process via the
FastAPI ``TestClient``, never port 9001 (``uvicorn`` is a stand-in in every
``main`` test), never ffmpeg (``audio.decode`` is the seam), never a model
(``Engine`` is built via loader, model paths and VAD factory; ``models`` is
forbidden), never the network, and every glossary file lives under ``tmp_path``
(``tmp_path_factory``, module-wide -- function-scoped fixtures do not go
together with ``@given``).

GENERATORS cross: endpoint x parameter (missing, empty, valid, broken at
every place) x file (none, empty, missing, broken, with entries) x
segment list (count, order, text down to the empty list) x
``response_format`` (the three valid ones and unknown) x language x the two
start values ``FUZZY_MIN_CHARS``/``FUZZY_DISTANCE_DIVISOR`` (configuration,
both sides under the same setting) x clock x second pass (six apps,
two read paths of the job).

Umlauts appear in prose and names of this file as ae/oe/ue; in
STRING LITERALS whose value counts (the requester's proper names, the
glossary grammar) they appear real -- there every byte is part of the case.
"""

import contextlib
import dataclasses
import inspect
import logging
import os
import sys
from concurrent.futures import Future
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from sttich import audio, models, server, stream
from sttich import glossary as G
from sttich import transcribe as T
from sttich.merge import MergedSegment

pytest.importorskip("fastapi")   # extra "server"
pytest.importorskip("httpx")     # dependency group "dev"

SR = audio.TARGET_SAMPLE_RATE

# Formats and fields verbatim from server-api.md (SA-7); here only as an axis
# or as a cross-check that the response stays unchanged.
FORMATS = ("json", "text", "verbose_json")
LANGUAGES = ("de", "en", "fr")

# The ten fields of the job status, verbatim from server-api.md (SA-6). A
# glossary field is none of them.
JOB_FIELDS = frozenset({
    "id", "status", "filename", "audio_seconds", "progress", "created",
    "started", "finished", "seconds", "error",
})

# The field list of ``server.Job`` as a LITERAL: the existing fields in
# unchanged order, the two new ones at the END.
JOB_FIELD_LIST = [
    "id", "filename", "speakers", "meeting_date", "prefix", "language",
    "status", "created", "started", "finished", "audio_seconds", "asr",
    "diarization", "error", "markdown", "merged", "glossary", "glossary_file",
    "record",
]

LOGGER = "sttich.glossary"

# The four broken inputs from docs/architecture/glossary.md ("BROKEN").
BROKEN_ENTRIES = ("= a", "a = ,b", "a = b,", "--- = x")


# --- Tools ------------------------------------------------------------------

@contextlib.contextmanager
def _patched(obj, name, value):
    """``setattr`` with rollback.

    Not pytest's ``monkeypatch``: that is function-scoped and does not go
    together with ``@given`` (HealthCheck.function_scoped_fixture).
    """
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def _module(name, value):
    """Puts a module into ``sys.modules`` and takes it out again."""
    old = sys.modules.get(name)
    sys.modules[name] = value
    try:
        yield
    finally:
        if old is None:
            del sys.modules[name]
        else:
            sys.modules[name] = old


class _Collector(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.NOTSET)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@contextlib.contextmanager
def _log_records(name=LOGGER, level=logging.INFO):
    """Log handler at the logger; the level must be set by the test, otherwise
    the root (WARNING) swallows every INFO line."""
    log = logging.getLogger(name)
    handler = _Collector()
    old_level, old_propagate = log.level, log.propagate
    log.addHandler(handler)
    log.setLevel(level)
    log.propagate = False
    try:
        yield handler.records
    finally:
        log.removeHandler(handler)
        log.setLevel(old_level)
        log.propagate = old_propagate


def _journal(records):
    """The SUBSTITUTION lines (INFO) as formatted texts.

    INFO only: the merge warnings are WARNING and belong to GL-5, not
    here.
    """
    return [r.getMessage() for r in records if r.levelno == logging.INFO]


class _Clock:
    """A SET clock for ``server.time`` -- not a stopwatch.

    ``perf_counter()`` advances by exactly one second per call, ``tick``
    pushes it further by an amount, ``time()`` stands still. Thus
    ``processing_seconds`` is an exact number: two readings, i.e. 1.0 -- and
    every piece of work that performs a substitution between the readings
    (``tick``) would be visible in that number.

    ``time()`` stays BELOW the real clock so that ``server._expire`` does not
    take the jobs of this run for expired.
    """

    def __init__(self, now=1_700_000_000.0, step=1.0):
        self.state = 0.0
        self.step = step
        self.readings = 0
        self._now = now

    def perf_counter(self):
        self.readings += 1
        self.state += self.step
        return self.state

    def tick(self, amount):
        self.state += amount

    def time(self):
        return self._now


# --- Stand-ins ---------------------------------------------------------------

class _Switch:
    """A pointer to the engine of the example.

    ``create_app`` binds the engine once; so that not every example builds its
    own app and its own TestClient (the construction costs more than the
    request), the app sees this switch and every example re-points it.
    """

    def __init__(self):
        self.target = None

    def __getattr__(self, name):
        return getattr(self.target, name)


class _GlossarySwitch:
    """The same for the ``glossary`` parameter of ``create_app``: the app
    binds it once, the example re-points the target (a REAL
    ``FileGlossary`` under ``tmp_path``)."""

    def __init__(self):
        self.target = None

    def __getattr__(self, name):
        return getattr(self.target, name)


_SWITCH = _Switch()
_GLOSSARY = _GlossarySwitch()


class _EngineStandIn:
    """EXACTLY the seven points that ``create_app`` reads from the engine
    (SA-4): ``model``, ``device``, ``jobs``, ``gpu.pending()``, ``dictate``,
    ``new_stream_session``, ``submit_job``. Every EIGHTH access is an error.

    Every call lands in ``log_records``: "never called on 400" is thus an
    assertion about an EMPTY list and not a hope.
    """

    model = "attrappe"
    device = "cpu"

    def __init__(self, segments=(), session=None):
        self.jobs = {}
        self.gpu = SimpleNamespace(pending=lambda: 0)
        self._segments = list(segments)
        self._session = session
        self.log_records = []

    def dictate(self, samples, language):
        self.log_records.append(("dictate", len(samples), language))
        return list(self._segments)

    def new_stream_session(self, language):
        self.log_records.append(("new_stream_session", language))
        assert self._session is not None, "this case wanted no session"
        return self._session

    def submit_job(self, job, audio_path):
        self.log_records.append(("submit_job", job))
        self.jobs[job.id] = job
        # The temp file of the upload goes away immediately: these tests do not
        # run a job in the pool, and nothing stays behind under /tmp.
        Path(audio_path).unlink(missing_ok=True)

    def __getattr__(self, name):
        raise AssertionError(
            f"create_app used an EIGHTH point of the engine: {name!r} "
            "-- SA-4 names exactly seven")


class _SessionStandIn:
    """The five points that the stream endpoint uses from the session.

    ``audio_seconds`` is GIVEN (the audio length of the body) and not derived
    from the endpoint.
    """

    def __init__(self, segments, audio_seconds=1.0):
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


class _Forbidden:
    """Every attribute access is an error (no network, no model cache)."""

    def __getattr__(self, name):
        raise AssertionError(f"forbidden in this test: {name!r}")


class _Pipeline:
    """Stand-in of the faster-whisper model: exactly the two points that the
    server uses -- ``transcribe`` (the warm-up) and the chain
    ``model.model.device`` from which SA-3 reads the ``device``."""

    def __init__(self):
        self.model = SimpleNamespace(model=SimpleNamespace(device="cpu"))

    def transcribe(self, samples, **kw):
        return iter(()), None


class _Gpu:
    """Stand-in of the GPU queue: runs every step immediately in the caller,
    without a thread."""

    def submit(self, priority, fn):
        fut = Future()
        fut.set_result(fn())
        return fut

    def pending(self):
        return 0


class _CountingFile(G.FileGlossary):
    """A REAL ``FileGlossary`` under ``tmp_path`` that counts its
    ``entries()`` calls -- so "read only on substitution" is a number and not
    a guess. Construction does not count (``FileGlossary`` deliberately reads
    once there, glossary.md)."""

    def __init__(self, path):
        self.calls = 0
        super().__init__(path)
        self.calls = 0

    def entries(self):
        self.calls += 1
        return super().entries()


# --- State: folder and the six apps ------------------------------------------

@pytest.fixture(scope="module")
def state(tmp_path_factory):
    """Module-wide state: a folder under ``tmp_path`` and the six apps.

    Module- and not function-scoped because ``@given`` does not tolerate a
    function-scoped fixture -- and because one TestClient per example costs
    more than the request (testing.md, 2026-10-02).
    """
    from fastapi.testclient import TestClient

    folder = tmp_path_factory.mktemp("glossary")
    empty = folder / "empty.txt"
    empty.write_text("", encoding="utf-8")
    broken = folder / "broken.txt"
    broken.write_text("= a\n", encoding="utf-8")
    missing = folder / "missing.txt"

    apps = {
        # ONE argument -- exactly how the existing bars build it.
        "without": server.create_app(_SWITCH),
        "none": server.create_app(_SWITCH, glossary=None),
        "switch": server.create_app(_SWITCH, glossary=_GLOSSARY),
        "missing": server.create_app(_SWITCH, glossary=G.FileGlossary(missing)),
        "empty": server.create_app(_SWITCH, glossary=G.FileGlossary(empty)),
        "broken": server.create_app(_SWITCH, glossary=G.FileGlossary(broken)),
    }
    return SimpleNamespace(
        folder=folder,
        clients={name: TestClient(app) for name, app in apps.items()},
    )


def _client(state, name, engine):
    """The TestClient of one of the six apps, with the engine of this example."""
    _SWITCH.target = engine
    return state.clients[name]


def _file_glossary(state, lines, *, name="glossary.txt", counting=False):
    """A REAL ``FileGlossary`` on a file under ``tmp_path``."""
    path = state.folder / name
    path.write_text("\n".join(lines), encoding="utf-8")
    return (_CountingFile if counting else G.FileGlossary)(path)


# --- The three endpoints -----------------------------------------------------

def _query(param, **more):
    """The query of a request; ``None`` means: the parameter is MISSING."""
    q = dict(more)
    if param is not None:
        q["glossary"] = param
    return q


def _post_dictation(client, *, param=None, language="de", fmt="json"):
    return client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"attrappe")},
        data={"language": language, "response_format": fmt},
        params=_query(param))


def _post_stream(client, *, param=None, language="de", fmt="json",
                 content=b"\0\0"):
    return client.post(
        "/v1/audio/stream", content=content,
        params=_query(param, language=language, response_format=fmt))


def _post_job(client, *, param=None, language="de", date_value="2026-10-06",
              prefix="", filename="meeting.m4a"):
    return client.post(
        "/v1/jobs",
        files={"file": (filename, b"attrappe")},
        data={"language": language, "date": date_value, "prefix": prefix},
        params=_query(param))


ENDPOINTS = ("dictation", "stream", "job")


def _request(state, endpoint, name, engine, **kw):
    """A request to one of the three endpoints of the same app."""
    client = _client(state, name, engine)
    if endpoint == "dictation":
        return _post_dictation(client, **kw)
    if endpoint == "stream":
        return _post_stream(client, **kw)
    return _post_job(client, **{k: v for k, v in kw.items() if k != "fmt"})


@contextlib.contextmanager
def _seams_behind():
    """Every seam BEHIND the glossary check is logged instead of done:
    ``_save_upload`` (no temp file), ``audio.decode`` (no ffmpeg),
    ``output.derive_date`` and ``server.Job`` (no job).

    Logged and not raised: an empty list is a precise assertion, an exception
    out of the seam would only be a second way into red.
    """
    traces = SimpleNamespace(uploads=[], decodes=[], dates=[], jobs=[])
    real = server.Job

    def _upload(file):
        traces.uploads.append(getattr(file, "filename", None))
        return Path("/this-file-is-never-written")

    def _decode(path):
        traces.decodes.append(path)
        return np.zeros(SR, dtype=np.float32)

    def _date(name, override=None):
        traces.dates.append((name, override))
        return date(2026, 10, 6)

    def _job(**kw):
        traces.jobs.append(kw)
        return real(**kw)

    with _patched(server, "_save_upload", _upload), \
            _patched(server.audio, "decode", _decode), \
            _patched(server.output, "derive_date", _date), \
            _patched(server, "Job", _job):
        yield traces


def _untouched(traces, engine):
    """What must NOT have happened after a 400 (SA-11)."""
    return (traces.uploads, traces.decodes, traces.dates, traces.jobs,
            engine.log_records, dict(engine.jobs)) == ([], [], [], [], [], {})


# --- Generators --------------------------------------------------------------

# Letters with umlauts, without the characters of the grammar (``=``, ``,``,
# ``;``, ``#``): so every generated entry is valid and is read back exactly as
# written when parsing.
LETTERS = "abcdefgiklmnoprstuvyzäöü"

word = st.text(alphabet=LETTERS, min_size=3, max_size=9)
# Names also with hyphen and space (``Berly-Server``, ``Berly
# Digital``): an entry may be wider than one word.
raw_name = st.one_of(
    word.map(str.capitalize),
    word,
    st.builds(lambda a, b, t: a.capitalize() + t + b.capitalize(),
              word, word, st.sampled_from(("-", " "))),
)
raw_entry = st.tuples(raw_name, st.lists(word, max_size=2))

# Times with three decimals (the rounding to 2 stays observable).
times = (st.integers(1, 3_600_000).filter(lambda n: n % 10).map(lambda n: n / 1000)
         | st.floats(0.0, 3600.0, allow_nan=False, allow_infinity=False))

SEPARATORS = (" ", ", ", ". ", " - ", "; ")


def _line(entry):
    """The grammar from glossary.md: ``Correct = Variant1, Variant2``."""
    name, variants = entry
    return f"{name} = {', '.join(variants)}" if variants else name


@st.composite
def cases(draw):
    """A whole case: request parameter, file lines and segments whose text
    REALLY contains the names and variants (also misspelled).

    Without the last property every substitution would be the identity and the
    tests would not bite; with it the axes cross hits, near hits and
    non-hits.
    """
    request_entries = draw(st.lists(raw_entry, max_size=3))
    file_entries = draw(st.lists(raw_entry, max_size=3))

    parts = [w for name, var in request_entries + file_entries
             for w in (name, *var)]
    mistyped = []
    for w in parts:
        if draw(st.booleans()):
            i = draw(st.integers(0, len(w) - 1))
            mistyped.append(w[:i] + draw(st.sampled_from(LETTERS)) + w[i + 1:])
    choice = parts + mistyped + draw(st.lists(word, max_size=4)) or ["nichts"]

    chunks = draw(st.lists(st.sampled_from(choice), max_size=8))
    separator = draw(st.sampled_from(SEPARATORS))
    count = draw(st.integers(1, 3))
    texts = [separator.join(chunks[i::count]) for i in range(count)]
    # The EMPTY segment list is an axis of its own (SA-7 knows it too).
    segments = [] if draw(st.booleans()) else [
        T.TranscriptSegment(draw(times), draw(times), text) for text in texts]

    # Without entries the parameter is the empty string -- then the axis
    # "missing" (None) crosses against it.
    param = "; ".join(_line(e) for e in request_entries)
    return SimpleNamespace(
        param=param if request_entries else draw(st.sampled_from((None, ""))),
        file_lines=[_line(e) for e in file_entries],
        segments=segments,
    )


@st.composite
def broken_parameters(draw):
    """A parameter in which AT LEAST one entry is broken (glossary.md,
    "BROKEN") -- at any place between valid entries."""
    good = [_line(e) for e in draw(st.lists(raw_entry, max_size=2))]
    bad = draw(st.lists(st.sampled_from(BROKEN_ENTRIES),
                        min_size=1, max_size=2))
    everything = good + bad
    place = draw(st.permutations(range(len(everything))))
    return "; ".join(everything[i] for i in place)


def _message(param):
    """The message that the endpoint MUST carry in ``detail``: ``str(exc)``
    of the ``GlossaryError`` from the same function that the server calls
    (reference implementation, explicitly allowed by SA-11)."""
    try:
        G.parse_param(param)
    except G.GlossaryError as exc:
        return str(exc)
    raise AssertionError(f"this parameter is not broken: {param!r}")


def _expected_entries(param, file_entries):
    """The expectation from server-api.md:
    ``merge(parse_param(param or ""), file)``."""
    return G.merge(G.parse_param(param or ""), file_entries)


def _raw_text(segments):
    """``" ".join(s.text for s in segments).strip()`` -- verbatim."""
    return " ".join(s.text for s in segments).strip()


# --- (1) Contract ------------------------------------------------------------

def test_contract_create_app_takes_the_glossary_as_second_parameter():
    """``create_app(engine, glossary=None, candidates=None)``: three parameters
    in this order, all POSITIONAL_OR_KEYWORD, the glossary still the
    SECOND, the two switches defaulting to ``None`` (the third one since
    server-api.md "Glossary Maintenance"). The defaults ``None`` are the reason
    from which the existing bars with ``create_app(engine)`` and
    ``create_app(engine, glossary=...)`` stay green."""
    sig = inspect.signature(server.create_app)
    assert list(sig.parameters) == ["engine", "glossary", "candidates"], sig
    for name in ("engine", "glossary", "candidates"):
        assert sig.parameters[name].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert sig.parameters["engine"].default is inspect.Parameter.empty
    assert sig.parameters["glossary"].default is None
    assert sig.parameters["candidates"].default is None


def test_contract_job_has_the_two_glossary_fields_at_the_end():
    """``Job`` gets ``glossary`` (default empty) and ``glossary_file``
    (default ``None``) at the END; every existing field stays in its place.
    The list stands here as a literal."""
    assert [f.name for f in dataclasses.fields(server.Job)] == JOB_FIELD_LIST
    job = server.Job(id="a" * 12, filename="x.m4a", speakers=None,
                     meeting_date="2026-10-06", prefix="", language="de")
    assert job.glossary == []
    assert job.glossary_file is None
    assert job.record is None
    # Two jobs do NOT share the list (default_factory, not default).
    second = server.Job(id="b" * 12, filename="y.m4a", speakers=None,
                        meeting_date="2026-10-06", prefix="", language="de")
    assert job.glossary is not second.glossary


@given(param=st.text(max_size=20), status=st.sampled_from(
    ("queued", "running", "done", "error")))
def test_contract_job_public_stays_verbatim_without_glossary(param, status):
    """SA-6 unchanged: ``Job.public()`` names exactly the ten fields -- no
    ``glossary``, no ``glossary_file``, even when both are set AT BUILD TIME.

    The two fields go into the constructor as keyword arguments: a
    ``dataclass`` accepts every attribute afterwards too, so a test that only
    assigns them checks nothing but itself.
    """
    job = server.Job(id="c" * 12, filename="x.m4a", speakers=None,
                     meeting_date="2026-10-06", prefix="", language="de",
                     status=status, glossary=G.parse_param("Berly"),
                     glossary_file=SimpleNamespace(entries=lambda: [], path=param))
    assert job.status == status
    assert set(job.public()) == JOB_FIELDS, sorted(set(job.public()) ^ JOB_FIELDS)


# No leading "-": the path stands as its OWN token behind the switch,
# and argparse takes a token like "-_" for an option ("expected one
# argument", code 2) -- measured 2026-10-06. The "-" stays in the region, only
# not at the beginning.
@given(path=st.text(alphabet="abc/._-", min_size=1, max_size=20).filter(
           lambda p: not p.startswith("-")),
       port=st.integers(1, 65535), threads=st.integers(1, 64),
       device=st.sampled_from(("auto", "cuda", "cpu")))
def test_contract_parser_knows_glossary_file_and_leaves_the_rest(path, port,
                                                                 threads,
                                                                 device):
    """``--glossary-file PATH`` lands in ``args.glossary_file``; WITHOUT the
    switch it is ``None``, and no other switch changes because of it."""
    parser = server._build_parser()
    rest = ["--port", str(port), "--threads", str(threads), "--device", device]
    without = parser.parse_args(rest)
    with_it = parser.parse_args(rest + ["--glossary-file", path])
    assert without.glossary_file is None
    assert with_it.glossary_file == path
    assert vars(with_it) == {**vars(without), "glossary_file": path}


# --- (2) 400 as the FIRST check ----------------------------------------------

@given(case=cases(), param=broken_parameters(),
       endpoint=st.sampled_from(ENDPOINTS), app=st.sampled_from(
           ("without", "none", "switch", "missing", "empty", "broken")),
       language=st.sampled_from(LANGUAGES), fmt=st.sampled_from(FORMATS))
def test_broken_parameter_is_exactly_400_and_nothing_happened(
        state, case, param, endpoint, app, language, fmt):
    """SA-11: EXACTLY 400 with EXACTLY the field ``detail`` and the text
    ``f"glossary: {message}"``; and no temp file, no ``audio.decode``,
    no ``derive_date``, no ``Job``, no ``dictate``, no
    ``new_stream_session``, no ``submit_job`` and no job in the directory.

    The file side is an axis: with file, without file, empty, missing and
    broken file -- the broken PARAMETER decides in every case.
    """
    _GLOSSARY.target = _file_glossary(state, case.file_lines)
    engine = _EngineStandIn(segments=case.segments,
                            session=_SessionStandIn(case.segments))
    with _seams_behind() as traces:
        answer = _request(state, endpoint, app, engine, param=param,
                          language=language, fmt=fmt)
    assert answer.status_code == 400, (param, answer.status_code, answer.text)
    assert answer.json() == {"detail": f"glossary: {_message(param)}"}
    assert _untouched(traces, engine), (traces, engine.log_records)


@given(param=broken_parameters(), endpoint=st.sampled_from(ENDPOINTS),
       fmt=st.text(alphabet="aJoOsSnN_", min_size=1, max_size=8).filter(
           lambda s: s not in FORMATS),
       language=st.sampled_from(LANGUAGES))
def test_glossary_answers_before_the_format_check(state, param, endpoint, fmt,
                                                  language):
    """server-api.md: for the stream BEFORE the format check -- and for the
    dictation the glossary is the first check anyway. An unknown
    ``response_format`` would OTHERWISE answer with its own 400 message; what
    MUST come out is the glossary message."""
    engine = _EngineStandIn(session=_SessionStandIn([]))
    with _seams_behind() as traces:
        answer = _request(state, endpoint, "none", engine, param=param,
                          language=language, fmt=fmt)
    assert answer.status_code == 400, answer.text
    assert answer.json() == {"detail": f"glossary: {_message(param)}"}
    assert _untouched(traces, engine), (traces, engine.log_records)


@given(param=broken_parameters(), seconds=st.integers(1, 3),
       excess=st.integers(1, 64), fmt=st.sampled_from(FORMATS))
def test_glossary_answers_before_the_content_length_check(state, param,
                                                          seconds,
                                                          excess, fmt):
    """server-api.md: for the stream before the ``Content-Length`` check and
    before a session is created. The same body would yield 413 without the
    parameter (SA-2) -- with a broken parameter it is 400."""
    limit = seconds * SR * stream.BYTES_PER_SAMPLE
    engine = _EngineStandIn(session=_SessionStandIn([]))
    with _patched(server, "STREAM_MAX_AUDIO_SECONDS", seconds), \
            _seams_behind() as traces:
        answer = _post_stream(_client(state, "none", engine), param=param,
                              fmt=fmt, content=bytes(limit + excess))
    assert answer.status_code == 400, answer.text
    assert answer.json() == {"detail": f"glossary: {_message(param)}"}
    assert _untouched(traces, engine), (traces, engine.log_records)


@given(param=broken_parameters(),
       date_value=st.sampled_from(("kein-datum", "2026-13-01", "6.10.2026",
                                   "2026-02-30")))
def test_glossary_answers_before_the_date_check(state, param, date_value):
    """server-api.md: for the job before ``output.derive_date`` and before a
    job is created. A broken ``date`` otherwise answers 400 itself (``date:
    ...``); with a broken parameter the glossary message stands there, and
    ``derive_date`` is not even called."""
    engine = _EngineStandIn()
    with _seams_behind() as traces:
        answer = _post_job(_client(state, "none", engine), param=param,
                           date_value=date_value)
    assert answer.status_code == 400, answer.text
    assert answer.json() == {"detail": f"glossary: {_message(param)}"}
    assert _untouched(traces, engine), (traces, engine.log_records)


# --- (3) Missing or empty is no error ----------------------------------------

@given(case=cases(), param=st.sampled_from((None, "")),
       endpoint=st.sampled_from(ENDPOINTS),
       app=st.sampled_from(("without", "none", "switch", "missing", "empty",
                            "broken")),
       fmt=st.sampled_from(FORMATS), language=st.sampled_from(LANGUAGES))
def test_missing_or_empty_parameter_is_no_error(state, case, param, endpoint,
                                                app, fmt, language):
    """server-api.md: "If the parameter is missing or empty, that is no error:
    empty glossary from the request" -- ``?glossary=`` answers 200 (the job
    202)."""
    _GLOSSARY.target = _file_glossary(state, case.file_lines)
    engine = _EngineStandIn(segments=case.segments,
                            session=_SessionStandIn(case.segments))
    # The seam from the module docstring ("never ffmpeg"): the dictation
    # branch would otherwise go through the real ffmpeg with eight stand-in
    # bytes. For "stream" and "job" it is without consequence -- they do not
    # call ``decode``.
    with _patched(server.audio, "decode",
                  lambda path: np.zeros(SR, dtype=np.float32)):
        answer = _request(state, endpoint, app, engine, param=param,
                          language=language, fmt=fmt)
    expected = 202 if endpoint == "job" else 200
    assert answer.status_code == expected, (param, answer.text)


# --- (4) Substitution for dictation and stream -------------------------------

def _dictation_answer(state, endpoint, app, case, *, fmt, language,
                      samples=16_000):
    """A dictation answer from one of the two dictation endpoints."""
    if endpoint == "dictation":
        engine = _EngineStandIn(segments=case.segments)
        with _patched(server.audio, "decode",
                      lambda path: np.zeros(samples, dtype=np.float32)):
            return _post_dictation(_client(state, app, engine),
                                   param=case.param, language=language, fmt=fmt)
    session = _SessionStandIn(case.segments, samples / SR)
    engine = _EngineStandIn(segments=case.segments, session=session)
    return _post_stream(_client(state, app, engine), param=case.param,
                        language=language, fmt=fmt)


@given(case=cases(), endpoint=st.sampled_from(("dictation", "stream")),
       with_file=st.booleans(), fmt=st.sampled_from(FORMATS),
       language=st.sampled_from(LANGUAGES),
       min_chars=st.integers(4, 8), divisor=st.integers(2, 6))
def test_dictation_and_stream_substitute_the_whole_text_and_every_segment(
        state, case, endpoint, with_file, fmt, language, min_chars, divisor):
    """SA-11: ``text`` is in all three formats
    ``replace(" ".join(segment texts).strip(), merge(param, file))``, and every
    ``verbose_json`` segment is ``replace(segment text, the same)``.

    The two start values are a CONFIGURATION axis: both sides -- endpoint and
    oracle -- run under the same setting, so the comparison checks the PLACE
    and not the value of the constants (that is pinned by GL-2).
    """
    glossary_file = (_file_glossary(state, case.file_lines) if with_file
                     else None)
    _GLOSSARY.target = glossary_file
    app = "switch" if with_file else "none"
    with _patched(G, "FUZZY_MIN_CHARS", min_chars), \
            _patched(G, "FUZZY_DISTANCE_DIVISOR", divisor):
        answer = _dictation_answer(state, endpoint, app, case, fmt=fmt,
                                   language=language)
        entries = _expected_entries(
            case.param, glossary_file.entries() if glossary_file else [])
        raw = _raw_text(case.segments)
        expected = G.replace(raw, entries)
        segment_texts = [G.replace(s.text, entries, log=False)
                         for s in case.segments]

    assert answer.status_code == 200, answer.text
    if fmt == "text":
        assert answer.text == expected
        return
    body = answer.json()
    assert body["text"] == expected, (case.param, raw)
    if fmt == "verbose_json":
        assert [s["text"] for s in body["segments"]] == segment_texts
        # The remaining fields stay SA-7: number, ids and rounding.
        assert [s["id"] for s in body["segments"]] == list(range(len(case.segments)))
        for entry, segment in zip(body["segments"], case.segments):
            assert entry["start"] == round(segment.start, 2)
            assert entry["end"] == round(segment.end, 2)
    else:
        assert set(body) == {"text"}, body


@given(case=cases(), endpoint=st.sampled_from(("dictation", "stream")),
       with_file=st.booleans(), language=st.sampled_from(LANGUAGES))
def test_the_journal_names_every_substitution_exactly_once(state, case, endpoint,
                                                           with_file, language):
    """glossary.md / server-api.md "Log": the segments are substituted with
    ``log=False``. That is observable on the journal lines: they are EXACTLY
    those of ONE run over the whole text -- a ``verbose_json`` writes not a
    single line more than a ``json``.
    """
    glossary_file = (_file_glossary(state, case.file_lines) if with_file
                     else None)
    _GLOSSARY.target = glossary_file
    app = "switch" if with_file else "none"
    entries = _expected_entries(
        case.param, glossary_file.entries() if glossary_file else [])

    with _log_records() as records:
        G.replace(_raw_text(case.segments), entries)
        expected = _journal(records)

    for fmt in FORMATS:
        with _log_records() as records:
            answer = _dictation_answer(state, endpoint, app, case, fmt=fmt,
                                       language=language)
        assert answer.status_code == 200, answer.text
        assert _journal(records) == expected, (fmt, _journal(records))


@given(case=cases(), endpoint=st.sampled_from(("dictation", "stream")),
       language=st.sampled_from(LANGUAGES))
def test_processing_seconds_does_not_include_the_substitution(state, case,
                                                              endpoint,
                                                              language):
    """server-api.md (decided 2026-10-05): ``processing_seconds``
    is computed BEFORE the call of ``_dictation_response`` and does NOT include
    the substitution.

    Measured on a SET clock and not on a stopwatch: two readings
    yield 1.0 s, and the substitution stand-in pushes the clock forward by
    1000 s on every call. If the substitution were part of the number, there
    would be at least 1000.
    """
    _GLOSSARY.target = None
    clock = _Clock()
    called = []

    def _substitute(text, entries, *, log=True, record=None):
        called.append((text, log))
        clock.tick(1000.0)
        return text

    with _patched(server, "time", clock), _patched(G, "replace", _substitute):
        answer = _dictation_answer(state, endpoint, "none", case,
                                   fmt="verbose_json", language=language)
    assert answer.status_code == 200, answer.text
    assert answer.json()["processing_seconds"] == 1.0, answer.json()
    assert clock.readings == 2, clock.readings
    if _expected_entries(case.param, []):
        assert called, "the substitution did not run at all"


# --- (5) Meeting job ---------------------------------------------------------

@contextlib.contextmanager
def _real_engine():
    """A REAL ``Engine`` via its seams: loader, model paths and
    VAD factory are stand-ins, ``models`` is forbidden (no network), the
    GPU queue computes in the caller. No model, no ffmpeg."""
    paths = models.ModelPaths(vad="vad-attrappe.onnx",
                              embedding="emb-attrappe.onnx")
    with _patched(server, "GpuQueue", _Gpu), \
            _patched(server, "models", _Forbidden()):
        yield server.Engine("int8", 4, "cpu",
                            loader=lambda **kw: _Pipeline(), paths=paths,
                            vad_factory=lambda path, threads: object())


def _run_job(engine, job, path, merged, markdown="# markdown-attrappe"):
    """``Engine._run_job`` via the seams from SA-10 (``audio.decode``,
    ``transcribe_meeting``, ``diarize.diarize``, ``merge.assign_speakers``,
    ``output.build_markdown``) -- never ffmpeg, never a model."""
    calls = []

    def _build(segments, meta, glossary=None):
        # ``list(segments)``: the OBJECTS, so that a substitution in place
        # would become visible here.
        calls.append(SimpleNamespace(segments=list(segments), meta=meta,
                                     glossary=glossary))
        return markdown

    engine.transcribe_meeting = lambda samples, **kw: []
    with _patched(server.audio, "decode",
                  lambda p: np.zeros(SR, dtype=np.float32)), \
            _patched(server.diarize, "diarize",
                     lambda samples, paths, **kw: []), \
            _patched(server.merge, "assign_speakers",
                     lambda transcript, speakers: list(merged)), \
            _patched(server.output, "build_markdown", _build):
        engine._run_job(job, path)
    return calls


segment_lists = st.lists(
    st.builds(MergedSegment, start=times, end=times,
              speaker=st.integers(0, 3),
              speaker_label=st.sampled_from(("Sprecher 1", "Sprecher 2")),
              text=st.text(alphabet=LETTERS + " .,-", max_size=24)),
    max_size=5)


@given(case=cases(), language=st.sampled_from(LANGUAGES),
       prefix=st.sampled_from(("", "2026-10-06_")))
def test_the_job_endpoint_attaches_the_entries_and_the_file_to_the_job(
        state, case, language, prefix):
    """server-api.md: ``POST /v1/jobs`` puts the parsed REQUEST entries into
    ``job.glossary`` and the ``create_app`` parameter into ``job.glossary_file``
    -- and does NOT read the file in doing so (``entries()`` zero times,
    glossary.md: "only on substitution"). The outside view stays SA-6."""
    glossary_file = _file_glossary(state, case.file_lines, counting=True)
    _GLOSSARY.target = glossary_file
    engine = _EngineStandIn()
    answer = _post_job(_client(state, "switch", engine), param=case.param,
                       language=language, prefix=prefix)

    assert answer.status_code == 202, answer.text
    assert set(answer.json()) == JOB_FIELDS
    assert len(engine.log_records) == 1, engine.log_records
    job = engine.log_records[0][1]
    assert job.glossary == G.parse_param(case.param or "")
    assert job.glossary_file is _GLOSSARY
    assert glossary_file.calls == 0, "the file was read already on submission"


@given(case=cases(), merged=segment_lists,
       later=st.lists(raw_entry, max_size=2))
def test_run_job_merges_at_the_end_and_substitutes_markdown_and_segments(
        state, case, merged, later):
    """SA-11 for the meeting job, at the seams from SA-10:

    * ``output.build_markdown`` is called EXACTLY ONCE, with the
      UNSUBSTITUTED list and ``glossary=merge(job.glossary, file)`` -- if
      ``_run_job`` passed the substituted list, it would substitute twice.
    * every segment in ``job.merged`` is ``replace(original text, entries,
      log=False)`` with otherwise equal fields, as a NEW object: the objects
      that ``build_markdown`` has seen still carry their original text
      afterwards.
    * the file is read EXACTLY ONCE, and only HERE: the content that is
      written AFTER submission still takes effect (``later``).
    * the journal stays empty -- ``log=False`` per segment.
    * the status handling from SA-10 is unchanged, and the upload file is
      deleted.
    """
    glossary_file = _file_glossary(state, case.file_lines, counting=True)
    _GLOSSARY.target = glossary_file
    engine = _EngineStandIn()
    answer = _post_job(_client(state, "switch", engine), param=case.param)
    assert answer.status_code == 202, answer.text
    job = engine.log_records[0][1]

    # Only NOW does the file get its final content: it is read at the end of
    # the job, not on submission.
    glossary_file.path.write_text("\n".join([_line(e) for e in later]),
                                  encoding="utf-8")
    # The timestamp MUST differ, otherwise FileGlossary rightly does not read
    # again (GL-6) and the test would only have been lucky.
    os.utime(glossary_file.path, ns=(0, 0))
    expected = _expected_entries(case.param, G.parse_file(
        glossary_file.path.read_text(encoding="utf-8")))
    originals = [s.text for s in merged]

    path = state.folder / "upload.m4a"
    path.write_bytes(b"attrappe")
    with _real_engine() as real, _log_records() as records:
        calls = _run_job(real, job, path, merged)

    assert job.status == "done", job.error
    assert job.started and job.finished and job.audio_seconds == 1.0
    assert not path.exists(), "the upload file is not deleted"
    assert glossary_file.calls == 1, glossary_file.calls
    assert _journal(records) == [], _journal(records)

    assert len(calls) == 1, calls
    assert calls[0].glossary == expected
    assert [s.text for s in calls[0].segments] == originals, \
        "build_markdown has seen the SUBSTITUTED list -- that substitutes twice"
    assert job.markdown == "# markdown-attrappe"

    assert len(job.merged) == len(merged)
    for new, old, text in zip(job.merged, merged, originals):
        assert new.text == G.replace(text, expected, log=False)
        assert (new.start, new.end, new.speaker, new.speaker_label) == \
            (old.start, old.end, old.speaker, old.speaker_label)
        if new.text != text:
            assert new is not old, "job.merged carries no new object"
    assert [s.text for s in merged] == originals, \
        "the segments have been changed in place"


@given(case=cases(), merged=segment_lists)
def test_the_read_paths_of_the_job_show_the_substituted_result(state, case,
                                                               merged):
    """The examples: ``GET /v1/jobs/{id}/result`` delivers the markdown,
    ``?format=json`` the segments substituted per segment, and ``GET
    /v1/jobs/{id}`` shows NO glossary. The read paths themselves do not
    change."""
    glossary_file = _file_glossary(state, case.file_lines)
    _GLOSSARY.target = glossary_file
    engine = _EngineStandIn()
    client = _client(state, "switch", engine)
    assert _post_job(client, param=case.param).status_code == 202
    job = engine.log_records[0][1]
    expected = _expected_entries(case.param, glossary_file.entries())

    path = state.folder / "upload2.m4a"
    path.write_bytes(b"attrappe")
    with _real_engine() as real:
        _run_job(real, job, path, merged)

    status = client.get(f"/v1/jobs/{job.id}")
    assert status.status_code == 200, status.text
    assert set(status.json()) == JOB_FIELDS

    as_json = client.get(f"/v1/jobs/{job.id}/result", params={"format": "json"})
    assert as_json.status_code == 200, as_json.text
    assert [s["text"] for s in as_json.json()["segments"]] == \
        [G.replace(s.text, expected, log=False) for s in merged]

    as_md = client.get(f"/v1/jobs/{job.id}/result")
    assert as_md.status_code == 200, as_md.text
    assert as_md.headers["content-type"] == "text/markdown; charset=utf-8"
    assert as_md.text == "# markdown-attrappe"


# --- (6) Differential: byte for byte without parameter and without file ------

SAME_APPS = ("without", "none", "missing", "empty", "broken")


def _comparable(answer):
    """Status code, media type and BODY -- the comparison that SA-11 names."""
    return (answer.status_code, answer.headers.get("content-type"),
            answer.content)


@given(case=cases(), param=st.sampled_from((None, "")),
       fmt=st.sampled_from(FORMATS + ("JSON", "unknown")),
       language=st.sampled_from(LANGUAGES))
def test_without_parameter_and_without_file_the_dictation_endpoints_answer_alike(
        state, case, param, fmt, language):
    """SA-11, differential: the same engine behind ``create_app(engine)`` (ONE
    argument), ``glossary=None`` and a ``FileGlossary`` on a missing, empty and
    broken file gives byte for byte the same answer -- also the 400 of an
    unknown format.

    So that the comparison holds byte for byte, the clock stands still: a new
    ``_Clock`` per request, so ``processing_seconds`` is a fixed number too.
    """
    _GLOSSARY.target = None
    case.param = param
    seen = {}
    for endpoint in ("dictation", "stream"):
        for app in SAME_APPS:
            with _patched(server, "time", _Clock()):
                answer = _dictation_answer(state, endpoint, app, case, fmt=fmt,
                                           language=language)
            seen.setdefault(endpoint, {})[app] = _comparable(answer)
        values = set(seen[endpoint].values())
        assert len(values) == 1, (endpoint, seen[endpoint])


@given(param=st.sampled_from((None, "")), language=st.sampled_from(LANGUAGES),
       date_value=st.sampled_from(("2026-10-06", "kein-datum")),
       prefix=st.sampled_from(("", "p_")))
def test_without_parameter_and_without_file_job_and_health_answer_alike(
        state, param, language, date_value, prefix):
    """The same comparison for ``POST /v1/jobs`` (202 and the 400 of a broken
    ``date``) and for ``/health`` -- five fields, no sixth (SA-3/SA-8).

    UUID and ``Job.created`` stand still during the comparison; otherwise two
    answers would differ in fields that have nothing to do with the
    glossary.
    """
    _GLOSSARY.target = None
    real = server.Job

    def _fixed_job(**kw):
        return real(**{**kw, "created": 1_700_000_000.0})

    uuid = SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="0" * 32))
    jobs, health = {}, {}
    for app in SAME_APPS:
        engine = _EngineStandIn()
        client = _client(state, app, engine)
        with _patched(server, "time", _Clock()), \
                _patched(server, "uuid", uuid), \
                _patched(server, "Job", _fixed_job):
            jobs[app] = _comparable(_post_job(client, param=param,
                                              language=language,
                                              date_value=date_value,
                                              prefix=prefix))
            health[app] = _comparable(client.get("/health"))
    assert len(set(jobs.values())) == 1, jobs
    assert len(set(health.values())) == 1, health
    assert jobs["without"][0] == (400 if date_value == "kein-datum" else 202), jobs


# --- (7) main() and --glossary-file ------------------------------------------

class _FileGlossaryStub:
    """Stand-in of ``G.FileGlossary`` for the ``main`` tests: it logs its
    construction, reads nothing and needs no path."""

    def __init__(self, log_records, path):
        log_records.append(("FileGlossary", path))
        self.path = path

    def entries(self):
        return []


@contextlib.contextmanager
def _main_environment(factory):
    """``main()`` without process start, without model and without port 9001:
    ``Engine``, ``create_app``, ``G.FileGlossary``, ``uvicorn`` and
    ``logging.basicConfig`` are stand-ins with ONE common log -- that is how
    the ORDER lands in it."""
    log_records = []

    class _Engine:
        def __init__(self, *args, **kw):
            log_records.append(("Engine", args, kw))

    class _Uvicorn:
        def run(self, app, **kw):
            log_records.append(("uvicorn", app, kw))

    def _basic(**kw):
        log_records.append(("basicConfig", kw))

    uvicorn = _Uvicorn()
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(server, "Engine", _Engine))
        stack.enter_context(_patched(server, "create_app", factory(log_records)))
        stack.enter_context(_patched(
            server.gloss, "FileGlossary",
            lambda path: _FileGlossaryStub(log_records, path)))
        stack.enter_context(_patched(logging, "basicConfig", _basic))
        stack.enter_context(_module("uvicorn", uvicorn))
        if hasattr(server, "uvicorn"):
            stack.enter_context(_patched(server, "uvicorn", uvicorn))
        yield log_records


def _one_arg(log_records):
    """The factory stand-in of the existing bars 03-08 and 04-09: EXACTLY ONE
    parameter. A second argument is a ``TypeError`` here -- and that is
    exactly why ``main()`` without the switch must not pass ``glossary=None``
    (finding 1, 2026-10-05)."""
    def _app(engine):
        log_records.append(("create_app", 1, None))
        return "app-one-arg"
    return _app


def _two_args(log_records):
    def _app(engine, glossary=None):
        log_records.append(("create_app", 2, glossary))
        return "app-two-args"
    return _app


@given(host=st.from_regex(r"[0-9a-z.]{1,12}", fullmatch=True),
       port=st.integers(1, 65535), threads=st.integers(1, 64),
       device=st.sampled_from(("auto", "cuda", "cpu")),
       engine_name=st.sampled_from(server.ENGINES))
def test_main_calls_create_app_without_the_switch_with_exactly_one_argument(
        host, port, threads, device, engine_name):
    """WITHOUT ``--glossary-file`` ``main()`` calls
    ``create_app(engine)`` with EXACTLY ONE argument and builds no
    ``FileGlossary``. The stand-in has one parameter: a second argument
    would be a ``TypeError`` and the test red."""
    argv = ["--host", host, "--port", str(port), "--threads", str(threads),
            "--device", device, "--engine", engine_name]
    if engine_name == "parakeet":
        argv += ["--device", "cpu"]
    with _main_environment(_one_arg) as log_records:
        assert server.main(argv) == 0
    names = [entry[0] for entry in log_records]
    assert "FileGlossary" not in names, log_records
    assert names == ["basicConfig", "Engine", "create_app", "uvicorn"], log_records
    assert log_records[-1][1] == "app-one-arg"
    assert log_records[-1][2]["host"] == host
    assert log_records[-1][2]["port"] == port


# No leading "-": the path stands as its OWN token behind the switch,
# and argparse takes a token like "-_" for an option ("expected one
# argument", code 2) -- measured 2026-10-06. The "-" stays in the region, only
# not at the beginning.
@given(path=st.text(alphabet="abc/._-", min_size=1, max_size=20).filter(
           lambda p: not p.startswith("-")),
       host=st.from_regex(r"[0-9a-z.]{1,12}", fullmatch=True),
       port=st.integers(1, 65535), threads=st.integers(1, 64))
def test_main_passes_the_file_glossary_only_with_the_switch(path, host,
                                                            port, threads):
    """WITH ``--glossary-file`` ``main()`` builds
    ``G.FileGlossary(args.glossary_file)`` and passes it as ``glossary=`` to
    ``create_app`` -- the same path, the same object."""
    argv = ["--host", host, "--port", str(port), "--threads", str(threads),
            "--glossary-file", path]
    with _main_environment(_two_args) as log_records:
        assert server.main(argv) == 0
    names = [entry[0] for entry in log_records]
    assert names == ["basicConfig", "Engine", "FileGlossary", "create_app",
                     "uvicorn"], log_records
    assert log_records[2][1] == path
    place, count, glossary = log_records[3]
    assert (place, count) == ("create_app", 2)
    assert isinstance(glossary, _FileGlossaryStub) and glossary.path == path
    assert log_records[-1][1] == "app-two-args"


def test_main_builds_no_glossary_without_a_path():
    """"``g = G.FileGlossary(args.glossary_file)`` ONLY if
    ``args.glossary_file``": an EMPTY path is no glossary, and then the call
    stays one-arg."""
    with _main_environment(_one_arg) as log_records:
        assert server.main(["--glossary-file", ""]) == 0
    assert [entry[0] for entry in log_records] == \
        ["basicConfig", "Engine", "create_app", "uvicorn"], log_records


@given(with_it=st.booleans())
def test_main_configures_logging_before_everything_else(with_it):
    """server-api.md "Log": ``logging.basicConfig`` with level INFO and a
    format that names the logger, BEFORE ``uvicorn.run`` -- otherwise no INFO
    line of the logger ``sttich.glossary`` reaches the journal."""
    argv = ["--glossary-file", "/tmp/g.txt"] if with_it else []
    factory = _two_args if with_it else _one_arg
    with _main_environment(factory) as log_records:
        assert server.main(argv) == 0
    assert log_records[0][0] == "basicConfig", log_records
    kw = log_records[0][1]
    assert kw.get("level") == logging.INFO, kw
    assert "%(name)s" in kw.get("format", ""), kw


# --- (8) The examples -------------------------------------------------------

def test_example_start_line_with_glossary_file():
    """"``python -m sttich.server --port 9001 --threads 8 --glossary-file
    /var/lib/sttich/glossary.txt``" (docs/architecture/operations.md,
    "Glossary File"). No port is opened in doing so: ``uvicorn`` is a
    stand-in."""
    argv = ["--port", "9001", "--threads", "8",
            "--glossary-file", "/var/lib/sttich/glossary.txt"]
    args = server._build_parser().parse_args(argv)
    assert (args.port, args.threads, args.host, args.glossary_file) == \
        (9001, 8, "0.0.0.0", "/var/lib/sttich/glossary.txt")
    with _main_environment(_two_args) as log_records:
        assert server.main(argv) == 0
    assert ("FileGlossary", "/var/lib/sttich/glossary.txt") in log_records
    assert log_records[-1][2]["port"] == 9001


def test_example_start_line_laptop_with_glossary_file():
    """"``python -m sttich.server --engine parakeet --device cpu --host
    127.0.0.1 --port 9001 --threads 4 --glossary-file
    ~/.config/sttich/glossary.txt``" (operations.md). The tilde stays as the
    shell has passed it -- the server does not interpret any path."""
    argv = ["--engine", "parakeet", "--device", "cpu", "--host", "127.0.0.1",
            "--port", "9001", "--threads", "4",
            "--glossary-file", "~/.config/sttich/glossary.txt"]
    args = server._build_parser().parse_args(argv)
    assert (args.engine, args.device, args.host, args.port, args.threads) == \
        ("parakeet", "cpu", "127.0.0.1", 9001, 4)
    assert args.glossary_file == "~/.config/sttich/glossary.txt"
    with _main_environment(_two_args) as log_records:
        assert server.main(argv) == 0
    assert ("FileGlossary", "~/.config/sttich/glossary.txt") in log_records


def test_example_default_start_without_glossary_file():
    """"Without the switch no glossary from a file (answers byte for
    byte unchanged)" -- and the default start still works:
    ``python -m sttich.server --port 9001 --threads 8``."""
    args = server._build_parser().parse_args(["--port", "9001", "--threads", "8"])
    assert args.glossary_file is None
    with _main_environment(_one_arg) as log_records:
        assert server.main(["--port", "9001", "--threads", "8"]) == 0
    assert [entry[0] for entry in log_records] == \
        ["basicConfig", "Engine", "create_app", "uvicorn"], log_records


@given(endpoint=st.sampled_from(ENDPOINTS), broken=st.sampled_from(BROKEN_ENTRIES))
def test_example_the_four_broken_inputs_are_400_each(state, endpoint, broken):
    """The examples / glossary.md "BROKEN": ``?glossary== a``,
    ``?glossary=a = ,b``, ``?glossary=a = b,`` and ``?glossary=--- = x`` are
    400 each with ``detail`` ``glossary: <message>``, "BEFORE everything else
    in the handler"."""
    engine = _EngineStandIn(session=_SessionStandIn([]))
    with _seams_behind() as traces:
        answer = _request(state, endpoint, "none", engine, param=broken)
    assert answer.status_code == 400, answer.text
    assert answer.json() == {"detail": f"glossary: {_message(broken)}"}
    assert _untouched(traces, engine)


def test_example_empty_parameter_answers_200():
    """"If the parameter is missing or empty, that is no error" --
    ``?glossary=`` answers 200 (server-api.md, the examples)."""
    engine = _EngineStandIn(segments=[T.TranscriptSegment(0.0, 1.0, "hallo")])
    _SWITCH.target = engine
    from fastapi.testclient import TestClient
    client = TestClient(server.create_app(_SWITCH))
    with _patched(server.audio, "decode",
                  lambda path: np.zeros(SR, dtype=np.float32)):
        answer = _post_dictation(client, param="")
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"text": "hallo"}
    # Without the DECLARATION this 200 would be worth nothing: FastAPI simply
    # ignores an unknown query parameter, and the test would also be green
    # against a server without a glossary.
    op = client.get("/openapi.json").json()["paths"][
        "/v1/audio/transcriptions"]["post"]
    assert ("glossary", "query") in {
        (p["name"], p["in"]) for p in op.get("parameters", [])}, op


def test_openapi_names_glossary_as_query_and_the_400_of_the_job():
    """desc / server-api.md "OpenAPI": all three endpoints declare the
    optional query parameter ``glossary``, and ``POST /v1/jobs`` declares
    its 400 (``date`` or ``glossary`` broken) -- so far undeclared. A schema,
    not a behaviour change; the existing interface tests check the ``responses`` as
    a SUBSET and stays green with it."""
    from fastapi.testclient import TestClient

    schema = TestClient(server.create_app(_EngineStandIn())).get(
        "/openapi.json").json()
    for path in ("/v1/audio/transcriptions", "/v1/audio/stream", "/v1/jobs"):
        op = schema["paths"][path]["post"]
        parameter = {p["name"]: p for p in op.get("parameters", [])}
        assert "glossary" in parameter, (path, sorted(parameter))
        assert parameter["glossary"]["in"] == "query", parameter["glossary"]
        assert not parameter["glossary"].get("required"), parameter["glossary"]
        assert "400" in op["responses"], (path, sorted(op["responses"]))


def test_example_the_proper_names_of_the_requester_per_query():
    """The examples, the curl grammar and the proper names of the requester:
    ``glossary=Photosphäre = Fotosfähre; Berly-Server; Berly Digital``.

    Measured 2026-10-06 (recomputed here):
    ``Fotosfähre`` hits the VARIANT exactly, ``Berli-Server`` hits
    ``Berly-Server`` fuzzily with d=1, and ``Berli`` alone hits nothing (the
    anchor ``Berly`` is 5 characters long and thus shorter than
    FUZZY_MIN_CHARS). This test calls ``create_app`` DIRECTLY (testing.md,
    factory function) and gives it a REAL ``FileGlossary``.
    """
    from fastapi.testclient import TestClient

    param = "Photosphäre = Fotosfähre; Berly-Server; Berly Digital"
    segments = [T.TranscriptSegment(0.0, 2.0, "Die Fotosfähre vom Berli-Server,"),
                T.TranscriptSegment(2.0, 4.0, "und Berli allein bei Berly Digital.")]
    engine = _EngineStandIn(segments=segments)
    _SWITCH.target = engine
    client = TestClient(server.create_app(_SWITCH, glossary=None))
    with _patched(server.audio, "decode",
                  lambda path: np.zeros(SR, dtype=np.float32)), \
            _log_records() as records:
        answer = _post_dictation(client, param=param, fmt="verbose_json")

    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["text"] == ("Die Photosphäre vom Berly-Server, "
                            "und Berli allein bei Berly Digital.")
    assert [s["text"] for s in body["segments"]] == [
        "Die Photosphäre vom Berly-Server,",
        "und Berli allein bei Berly Digital.",
    ]
    # The journal lines: EXACTLY those of the ONE run over the whole text
    # (per segment the substitution runs with log=False).
    assert _journal(records) == [
        "Fotosfähre → Photosphäre (exact, d=0)",
        "Berli-Server → Berly-Server (fuzzy, d=1)",
    ]


def test_example_the_file_supplements_the_request_and_is_not_overwritten(
        state):
    """"The parameter always supplements the file" (prior decision,
    server-api.md): the names from the file take effect next to those of the
    request.

    This test also calls ``create_app`` DIRECTLY (testing.md, factory
    function), with a REAL ``FileGlossary`` under ``tmp_path`` and without the
    switch -- the engine stand-in goes into the factory directly.
    """
    from fastapi.testclient import TestClient

    path = state.folder / "supplement.txt"
    path.write_text("Berly-Server\n# ein Kommentar\n", encoding="utf-8")
    segments = [T.TranscriptSegment(0.0, 2.0, "Die Fotosfähre vom Berli-Server.")]
    engine = _EngineStandIn(segments=segments)
    client = TestClient(server.create_app(engine,
                                          glossary=G.FileGlossary(path)))
    with _patched(server.audio, "decode",
                  lambda _path: np.zeros(SR, dtype=np.float32)):
        answer = _post_dictation(client, param="Photosphäre = Fotosfähre")
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"text": "Die Photosphäre vom Berly-Server."}
