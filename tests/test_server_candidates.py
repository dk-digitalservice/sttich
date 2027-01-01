# why: SA-19, SA-20, contract server.create_app, contract server._build_parser, contract server.main, examples goal.examples
"""Test module for glossary maintenance in the server (docs/architecture/server-api.md, SA-19, SA-20,
section "Glossary maintenance -- candidate endpoints, no auth", revision
2026-11-15, third cut).

SA-19 pins the PLACES, not the correctness of the box: that is carried by
KA-1 through KA-6, GL-6, GL-16 and GL-17. Therefore ``candidates.check_report``,
``candidates.check_decision``, ``Box.report/open/archive/decide``
and ``FileGlossary.entries`` are ORACLES here (docs/architecture/testing.md, 2026-10-05: "a test
module over a PLACE may take the function as an oracle"). The contract reads
"the same function": the response of a POST is exactly what that same
function produces on the SAME files (state restored to before the request,
same clock, same id sequence, same raising seams), and the
file state afterwards is byte-for-byte identical.

What is pinned:

1. EVERY one of the five endpoints, over app forms (``create_app(engine)``
   with ONE argument, ``glossary=`` alone, ``candidates=`` alone, both;
   terse, with explicit ``None`` and positional) x header x body x
   file glossary x box state x raising seam: status code as LITERAL per case
   (404/400/409/500/200, per SA-7), ``detail`` verbatim, never 401/403/422;
   without the flag 404 before any file access (counters on ``_read``,
   ``_append``, ``_replace``), before body validation and without a log line;
   on 400 no byte written; no endpoint reads an attribute of the engine
   (the stub records EVERY access and raises outside the seven
   points of SA-4).
2. NO endpoint reads the ``Authorization`` header: differential of the same
   scene without vs with ``Bearer``, ``Basic`` and garbage -- status code,
   media type, body and file state identical.
3. WITHOUT ``candidates=`` all previous endpoints are byte-for-byte as in
   the app with ``candidates=None`` (clock, UUID and ``Job.created`` patched).
4. ``main()`` and ``_build_parser`` (SA-20): a main environment whose
   stubs record EVERY argument (docs/architecture/testing.md, 2026-10-20).
5. Contract: the five routes always registered, POST ``async def``, GET
   ``sync def``, error codes in the schema, no 401/403.
6. The examples from goal.examples: as fixed start cases in the property test
   and, where they need a SEQUENCE of requests, with spelled-out
   expectations in their own tests.

HYGIENE (docs/architecture/testing.md, "Test hygiene"): everything in-process via the
FastAPI ``TestClient``, ``create_app`` is called DIRECTLY (factory function);
never port 9001 (``uvicorn`` is a stub in every ``main`` test), never a
model (``server.Engine`` is a stub there, never built otherwise), never
ffmpeg (``audio.decode`` is the seam), every file under ``tmp_path``
(``tmp_path_factory``, module-wide -- function-scoped fixtures do not work
with ``@given``).

Umlauts appear in prose and names as ae/oe/ue; in strings whose value
matters they appear as real characters.
"""

import base64
import contextlib
import dataclasses
import inspect
import io
import itertools
import json
import logging
import os
import shutil
import string
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from sttich import audio, guard, server
from sttich import glossary as G
from sttich import candidates as C
from sttich import transcribe as T

pytest.importorskip("fastapi")   # Extra "server"
pytest.importorskip("httpx")     # Dependency group "dev"

LENIENT = settings(suppress_health_check=[
    HealthCheck.too_slow, HealthCheck.data_too_large])

LOG_CANDIDATES = "sttich.candidates"
LOG_GLOSSARY = "sttich.glossary"
SEAMS = ("_read", "_append", "_replace")

# The five endpoints, verbatim from server-api.md.
PATHS = {
    "glossary": ("GET", "/v1/glossary"),
    "open": ("GET", "/v1/glossary/candidates"),
    "report": ("POST", "/v1/glossary/candidates"),
    "decide": ("POST", "/v1/glossary/candidates/decide"),
    "archive": ("GET", "/v1/glossary/candidates/archive"),
}
ENDPOINTS = tuple(PATHS)

# The seven points of the engine (SA-4).
SEVEN = ("model", "device", "jobs", "gpu", "dictate", "new_stream_session",
         "submit_job")

CLOCK = 1_763_200_000.0      # the patched clock of the box (2025-11-15)
SR = audio.TARGET_SAMPLE_RATE

NO_FOLDER = "no-folder"     # box state: the directory is missing
UNCHANGED = "unchanged"         # glossary file after build: untouched


# --- Toolkit ----------------------------------------------------------------

@contextlib.contextmanager
def _patched(obj, name, value):
    """``setattr`` with rollback (``monkeypatch`` is function-scoped and
    does not work with ``@given``)."""
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def _module(name, value):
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
def _log_records():
    """Log handler on ``sttich.candidates`` AND ``sttich.glossary``, level
    DEBUG -- otherwise the root swallows every INFO line."""
    collector = _Collector()
    old = []
    for name in (LOG_CANDIDATES, LOG_GLOSSARY):
        log = logging.getLogger(name)
        old.append((log, log.level, log.propagate))
        log.addHandler(collector)
        log.setLevel(logging.DEBUG)
        log.propagate = False
    try:
        yield collector.records
    finally:
        for log, level, propagate in old:
            log.removeHandler(collector)
            log.setLevel(level)
            log.propagate = propagate


def _info_candidates(records):
    return [r.getMessage() for r in records
            if r.name == LOG_CANDIDATES and r.levelno == logging.INFO]


@contextlib.contextmanager
def _seams(raises=None, message="Platte voll"):
    """Counters on the three file seams of the box; ``raises`` names the seam
    that raises ``OSError(28, message)`` instead of writing. Plus counters on
    the two checks (a 404 must not reach them either)."""
    counters = Counter()
    real = {n: getattr(C, n) for n in SEAMS + ("check_report",
                                               "check_decision")}

    def _seam(name):
        def seam(*args, **kw):
            counters[name] += 1
            if name == raises:
                raise OSError(28, message)
            return real[name](*args, **kw)
        return seam

    with contextlib.ExitStack() as stack:
        for name in real:
            stack.enter_context(_patched(C, name, _seam(name)))
        yield counters


class _Uuid:
    """A patched id sequence for ``candidates.uuid``: the same sequence for
    request and oracle. The first 12 hex characters are the number."""

    def __init__(self):
        self.n = 0

    def uuid4(self):
        self.n += 1
        return SimpleNamespace(hex=f"{self.n:012x}" + "f" * 20)


def _snapshot(folder):
    """The entire file state under ``folder``: directories and bytes."""
    directories, files = set(), {}
    for root, _, names in os.walk(folder):
        rel = Path(root).relative_to(folder)
        directories.add(str(rel))
        for name in names:
            files[str(rel / name)] = (Path(root) / name).read_bytes()
    return frozenset(directories), files


def _restore(folder, snapshot):
    shutil.rmtree(folder)
    folder.mkdir()
    directories, files = snapshot
    for rel in sorted(directories):
        (folder / rel).mkdir(parents=True, exist_ok=True)
    for rel, data in files.items():
        (folder / rel).write_bytes(data)


def _as_json(entry):
    """``G.Entry`` without ``source``: name, variants, literal, line."""
    return {"name": entry.name, "variants": list(entry.variants),
            "literal": list(entry.literal), "line": entry.line}


def _json_roundtrip(value):
    return json.loads(json.dumps(value))


# --- Stubs -------------------------------------------------------------------

class _Engine:
    """Engine stub: EXACTLY the seven points of SA-4, and EVERY access
    is recorded in ``accesses`` -- "no handler reads the engine" is thus an
    assertion on an empty list. Every eighth name raises."""

    def __init__(self, segments=(), audio_seconds=1.0):
        jobs = {}

        def dictate(samples, language):
            return list(segments)

        def new_stream_session(language):
            return _Session(segments, audio_seconds)

        def submit_job(job, audio_path):
            jobs[job.id] = job
            Path(audio_path).unlink(missing_ok=True)

        points = {"model": "stub", "device": "cpu", "jobs": jobs,
                  "gpu": SimpleNamespace(pending=lambda: 0),
                  "dictate": dictate, "new_stream_session": new_stream_session,
                  "submit_job": submit_job}
        assert set(points) == set(SEVEN)
        object.__setattr__(self, "_points", points)
        object.__setattr__(self, "accesses", [])

    def __getattribute__(self, name):
        if name in ("_points", "accesses") or name.startswith("__"):
            return object.__getattribute__(self, name)
        object.__getattribute__(self, "accesses").append(name)
        points = object.__getattribute__(self, "_points")
        if name not in points:
            raise AssertionError(
                f"an EIGHTH point of the engine: {name!r} -- SA-4 names seven")
        return points[name]


class _Session:
    def __init__(self, segments, audio_seconds):
        self._segments = list(segments)
        self.audio_seconds = float(audio_seconds)
        self.bytes_fed = 0

    def feed(self, data):
        self.bytes_fed += len(data)

    def finish(self):
        return list(self._segments)

    def abort(self):
        pass


# --- State per example -------------------------------------------------------

@pytest.fixture(scope="module")
def basis(tmp_path_factory):
    return tmp_path_factory.mktemp("candidates-server")


_COUNTER = itertools.count()


def _build(engine, g, k, call):
    """``create_app`` DIRECTLY, in the form of the scene."""
    if call == "positional":
        return server.create_app(engine, g, k)
    if call == "full":
        return server.create_app(engine, glossary=g, candidates=k)
    kw = {}
    if g is not None:
        kw["glossary"] = g
    if k is not None:
        kw["candidates"] = k
    return server.create_app(engine, **kw)


def _write(path, data):
    """Writes (or deletes when ``None``) and advances the stamp safely
    forward -- ``FileGlossary`` only reads on changed (mtime_ns, size)."""
    if data is None:
        path.unlink(missing_ok=True)
        return
    old = path.stat().st_mtime_ns if path.exists() else None
    path.write_bytes(data)
    if old is not None:
        new = old + 7_000_000_000
        os.utime(path, ns=(new, new))


def _setup(basis, scene):
    from fastapi.testclient import TestClient

    folder = basis / f"s{next(_COUNTER)}"
    folder.mkdir()
    gpath = folder / "glossary.txt"
    if scene.glossary_file is not None:
        gpath.write_bytes(scene.glossary_file)
    kfolder = folder / "k"
    if scene.box_file != NO_FOLDER:
        kfolder.mkdir()
        if scene.box_file is not None:
            (kfolder / "candidates.jsonl").write_bytes(scene.box_file)
        if scene.archive_file is not None:
            (kfolder / "candidates.archive.jsonl").write_bytes(scene.archive_file)
    with _log_records():
        g = G.FileGlossary(gpath) if scene.with_glossary else None
        k = (C.CandidateBox(kfolder / "candidates.jsonl",
                      glossary_path=gpath if scene.box_gpath else None,
                      clock=lambda: CLOCK)
             if scene.with_box else None)
    if scene.glossary_after != UNCHANGED:
        _write(gpath, scene.glossary_after)
    engine = _Engine()
    app = _build(engine, g, k, scene.call)
    engine.accesses.clear()
    return SimpleNamespace(folder=folder, g=g, k=k, engine=engine,
                           client=TestClient(app))


def _request(client, scene, header):
    method, path = PATHS[scene.endpoint]
    headers = {}
    if header is not None:
        headers["Authorization"] = header
    if scene.content_type is not None:
        headers["Content-Type"] = scene.content_type
    if method == "GET":
        return client.get(path, headers=headers)
    return client.post(path, content=scene.body, headers=headers)


def _drive(built, scene, header):
    """A request under patched id sequence, counters and log."""
    with _log_records() as records, _seams(scene.raises, scene.error_text) as counters, \
            _patched(C, "uuid", _Uuid()):
        response = _request(built.client, scene, header)
    return response, counters, records


# --- Generators -------------------------------------------------------------

# Letters without the characters of the glossary grammar (``=``, ``,``, ``;``,
# ``#``, ``!``): every generated entry is valid and reads back the same.
LETTERS = "abcdefgiklmnoprstuvyzäöüABDFKMPS"
word = st.text(alphabet=LETTERS, min_size=3, max_size=9)


def _glossary_line(name, variants, marked):
    parts = [("!" if m else "") + t for t, m in
             zip((name, *variants), marked)]
    return parts[0] if len(parts) == 1 else \
        parts[0] + " = " + ", ".join(parts[1:])


@st.composite
def glossary_entries(draw):
    """(lines, all spellings) -- names and variants from ``word``, the
    ``!`` on any spelling."""
    lines, spellings = [], []
    for _ in range(draw(st.integers(0, 4))):
        name = draw(word)
        variants = draw(st.lists(word, max_size=3))
        marked = draw(st.lists(st.booleans(), min_size=1 + len(variants),
                               max_size=1 + len(variants)))
        lines.append(_glossary_line(name, variants, marked))
        spellings += [name, *variants]
    return lines, spellings


def _glossary_bytes(draw, kind, lines):
    text = "\n".join(lines) + draw(st.sampled_from(("", "\n")))
    if kind == "missing":
        return None
    if kind == "empty":
        return b""
    if kind == "comment":
        return b"# just a comment\n"
    if kind == "entries":
        return text.encode("utf-8")
    if kind == "broken":
        return (text + "\n= a\n").encode("utf-8")
    return text.encode("utf-8") + b"\n\xff\xfe\n"        # not UTF-8


GLOSSARY_KINDS = ("missing", "empty", "comment", "entries", "broken",
                  "not_utf8")

BROKEN_LINES = (b"{kaputt\n", b"[]\n", b"\xff\xfe\n", b"\n", b"   \n",
                b'{"id": "x"}\n', b'{"id": 5, "heard": "a"}\n')


def _message(i, wrong, host, rest):
    return {"id": f"m{i:03d}", "ts": "2026-11-15T10:00:00+00:00",
            "host": host, "heard": wrong, "guess": rest[0],
            "sentence": rest[1], "context": rest[2]}


def _line(d):
    return json.dumps(d, ensure_ascii=False).encode("utf-8") + b"\n"


@st.composite
def box_states(draw, wrong_pool):
    """(bytes | None | NO_FOLDER, archive bytes | None, open ids)."""
    kind = draw(st.sampled_from(("missing", NO_FOLDER, "empty", "lines")))
    if kind == NO_FOLDER:
        return NO_FOLDER, None, []
    messages = [
        _message(i, draw(st.sampled_from(wrong_pool)),
                 draw(st.sampled_from(("desktop", "laptop", "tablet"))),
                 draw(st.lists(st.sampled_from(("", "Satz", "Kontext")),
                               min_size=3, max_size=3)))
        for i in range(draw(st.integers(0, 5)))]
    lines = [_line(m) for m in messages]
    lines += draw(st.lists(st.sampled_from(BROKEN_LINES), max_size=3))
    lines = draw(st.permutations(lines))
    data = b"".join(lines)
    if data and draw(st.booleans()):
        data = data[:-1]                       # half last line
    box = {"missing": None, "empty": b"", "lines": data}[kind]
    archive = None
    if draw(st.booleans()):
        old = [{**_message(100 + i, draw(word), "desktop", ("", "", "")),
                "decision": draw(st.sampled_from(C.DECISIONS)),
                "decided_at": "2026-11-15T11:00:00+00:00", "reason": "",
                "entry": ""} for i in range(draw(st.integers(0, 3)))]
        archive = b"".join([_line(a) for a in old]
                           + draw(st.lists(st.sampled_from(BROKEN_LINES),
                                           max_size=2)))
    ids = [m["id"] for m in messages] if kind == "lines" else []
    return box, archive, ids


def _too_long(field):
    return "x" * (C.MAX_CHARS[field] + 1)


# Broken report bodies: every limit exceeded by one and every form that
# candidates.md rejects (server-api.md: never 422, even without JSON).
BROKEN_REPORT = (
    b"", b"kein json", b"[]", b"null", b'"text"', b"\xff\xfe",
    b'{"host": "desktop"}',
    b'{"candidates": []}',
    json.dumps({"host": "", "candidates": []}).encode(),
    json.dumps({"host": "   ", "candidates": []}).encode(),
    json.dumps({"host": 5, "candidates": []}).encode(),
    json.dumps({"host": "desktop", "candidates": {}}).encode(),
    json.dumps({"host": "desktop", "candidates": ["Pferdium"]}).encode(),
    json.dumps({"host": "desktop", "candidates": [{"heard": ""}]}).encode(),
    json.dumps({"host": "desktop", "candidates": [{"heard": "!!!"}]}).encode(),
    json.dumps({"host": "desktop", "candidates": [{"sentence": "x"}]}).encode(),
    json.dumps({"host": "desktop",
                "candidates": [{"heard": "a", "guess": 5}]}).encode(),
    json.dumps({"host": _too_long("host"), "candidates": []}).encode(),
    *(json.dumps({"host": "desktop",
                  "candidates": [{"heard": "Pferdium", field: _too_long(field)}
                                 if field != "heard" else
                                 {"heard": _too_long("heard")}]}).encode()
      for field in ("heard", "guess", "sentence", "context")),
    json.dumps({"host": "desktop",
                "candidates": [{"heard": "a"}] * (C.MAX_PER_REQUEST + 1)}).encode(),
)

BROKEN_DECIDE = (
    b"", b"kein json", b"[]", b"null", b"\xff",
    b'{"decision": "vielleicht"}',
    b'{"ids": ["m000"]}',
    b'{"ids": "m000", "decision": "reject"}',
    b'{"ids": [5], "decision": "reject"}',
    b'{"ids": [], "decision": "reject"}',
    b'{"decision": "reject"}',
    b'{"ids": ["m000"], "decision": "reject", "entry": "A = b"}',
    b'{"decision": "accept"}',
    b'{"decision": "accept", "entry": ""}',
    b'{"decision": "accept", "entry": "= a"}',
    b'{"decision": "accept", "entry": "A = b; C = d"}',
    b'{"decision": "accept", "entry": "A", "reason": 7}',
    json.dumps({"ids": [_too_long("id")], "decision": "reject"}).encode(),
    json.dumps({"ids": ["m000"] * (C.MAX_PER_REQUEST + 1),
                "decision": "reject"}).encode(),
    json.dumps({"decision": "accept",
                "entry": _too_long("entry")}).encode(),
    json.dumps({"ids": ["m000"], "decision": "reject",
                "reason": _too_long("reason")}).encode(),
)


@st.composite
def report_bodies(draw, wrong_pool):
    if draw(st.integers(0, 3)) == 0:
        return draw(st.sampled_from(BROKEN_REPORT))
    candidates = []
    for _ in range(draw(st.integers(0, 6))):
        c = {"heard": draw(st.sampled_from(wrong_pool))
             + draw(st.sampled_from(("", " ", "s")))}
        for field in ("guess", "sentence", "context"):
            value = draw(st.sampled_from((None, "fehlt", "", "Ferdium",
                                          "ich starte Pferdium")))
            if value != "fehlt":
                c[field] = value
        candidates.append(c)
    host = draw(st.sampled_from(("desktop", " laptop ", "tablet")))
    return json.dumps({"host": host, "candidates": candidates},
                      ensure_ascii=draw(st.booleans())).encode("utf-8")


@st.composite
def decide_bodies(draw, ids, spellings):
    if draw(st.integers(0, 3)) == 0:
        return draw(st.sampled_from(BROKEN_DECIDE))
    o = {}
    pool = ids + ["unknown", "m999"]
    choice = draw(st.sampled_from(("missing", "null", "list", "list", "list")))
    if choice == "null":
        o["ids"] = None
    elif choice == "list":
        o["ids"] = draw(st.lists(st.sampled_from(pool), max_size=5))
    o["decision"] = draw(st.sampled_from(
        ("accept", "accept", "reject", " reject ")))
    new_word = draw(word)
    foreign = draw(st.sampled_from(spellings)) if spellings else new_word
    entry = draw(st.sampled_from((
        f"{new_word} = {draw(word)}",                 # new
        foreign,                                   # already present / name
        f"{new_word}x = {foreign}",                     # colliding
        f"!{new_word} = !{draw(word)}",               # with !
        f"{new_word};",                               # with ; -- ONE entry
        f"{new_word} = a; {foreign}",                   # with ; -- two entries
        "Ferdium = Pferdium",
        None,
    )))
    if o["decision"].strip() == "accept" or draw(st.integers(0, 4)) == 0:
        if entry is not None:
            o["entry"] = entry
    reason = draw(st.sampled_from((None, "fehlt", "", "Name der App")))
    if reason != "fehlt":
        o["reason"] = reason
    return json.dumps(o, ensure_ascii=draw(st.booleans())).encode("utf-8")


# Header values: only printable ASCII without edge whitespace -- httpx and h11
# read CR, LF and edge whitespace as syntax, not as value (docs/architecture/testing.md,
# 2026-10-06: whoever generates a header value trims the syntax away).
TOKEN = st.text(alphabet=string.ascii_letters + string.digits + "-._~+/=",
                min_size=1, max_size=40)
header_values = st.one_of(
    TOKEN.map(lambda t: "Bearer " + t),
    st.binary(min_size=1, max_size=30).map(
        lambda b: "Basic " + base64.b64encode(b).decode("ascii")),
    st.text(alphabet=string.ascii_letters + string.digits
            + " !#$%&'*+-.^_`|~:;,=/?@[](){}<>\"", min_size=1, max_size=40)
    .map(str.strip).filter(bool),
)


@st.composite
def scenes(draw):
    entries, spellings = draw(glossary_entries())
    glossary_kind = draw(st.sampled_from(GLOSSARY_KINDS))
    after = UNCHANGED
    if draw(st.integers(0, 3)) == 0:
        lines2, _ = draw(glossary_entries())
        after = _glossary_bytes(draw, draw(st.sampled_from(GLOSSARY_KINDS)),
                                lines2)
    wrong_pool = spellings + ["Pferdium", "Ferdium", "Berli",
                              "Fotosphäre"]
    box, archive, ids = draw(box_states(wrong_pool))
    endpoint = draw(st.sampled_from(ENDPOINTS))
    if endpoint == "report":
        body = draw(report_bodies(wrong_pool))
    elif endpoint == "decide":
        body = draw(decide_bodies(ids, spellings))
    else:
        body = None
    return SimpleNamespace(
        with_glossary=draw(st.booleans()), with_box=draw(st.booleans()),
        call=draw(st.sampled_from(("terse", "full", "positional"))),
        box_gpath=draw(st.booleans()),
        glossary_file=_glossary_bytes(draw, glossary_kind, entries),
        glossary_after=after,
        box_file=box, archive_file=archive,
        endpoint=endpoint, body=body,
        content_type=draw(st.sampled_from((None, "application/json",
                                           "text/plain"))),
        raises=draw(st.sampled_from((None, None, "_append", "_replace"))),
        error_text=draw(st.sampled_from(("Platte voll", "Keine Berechtigung"))),
    )


def _scene(**kw):
    """A fixed scene (start case) with defaults."""
    defaults = dict(
        with_glossary=True, with_box=True, call="terse", box_gpath=True,
        glossary_file=b"", glossary_after=UNCHANGED, box_file=None,
        archive_file=None, endpoint="report", body=None, content_type=None,
        raises=None, error_text="Platte voll")
    defaults.update(kw)
    return SimpleNamespace(**defaults)


PROBE_REPORT = json.dumps({"host": "desktop", "candidates": [{
    "heard": "Pferdium", "guess": "Ferdium", "sentence": "ich starte Pferdium",
    "context": "Chat-App einrichten"}]}).encode("utf-8")
FERDIUM = b"Ferdium = Pferdium\n"
ONE_OPEN = _line(_message(0, "Pferdium", "desktop", ("", "", "")))

# Fixed start cases: the contract cases and goal.examples.
FIXED_SCENES = (
    # operations.md, probe: covered by `Ferdium = Pferdium`, without reported.
    _scene(glossary_file=FERDIUM, body=PROBE_REPORT),
    _scene(glossary_file=b"", body=PROBE_REPORT),
    _scene(glossary_file=b"", box_file=ONE_OPEN, body=PROBE_REPORT),
    # server-api.md: without file glossary (glossary=) nothing is covered --
    # even if the box has a glossary_path with the line.
    _scene(with_glossary=False, glossary_file=FERDIUM, body=PROBE_REPORT),
    # operations.md, probe: decide accept writes the line, archives.
    _scene(endpoint="decide", glossary_file=b"", box_file=ONE_OPEN,
           body=json.dumps({"ids": ["m000"], "decision": "accept",
                            "entry": "Ferdium = Pferdium"}).encode()),
    # without --candidates-file: the four candidate endpoints 404.
    *(_scene(with_box=False, endpoint=e, body=b"kein json")
      for e in ("open", "report", "decide", "archive")),
    # server-api.md: accept without --glossary-file (box without glossary_path).
    _scene(endpoint="decide", box_gpath=False, box_file=ONE_OPEN,
           body=json.dumps({"ids": ["m000"], "decision": "accept",
                            "entry": "Ferdium = Pferdium"}).encode()),
    # No JSON: 400, never 422 -- on both POSTs.
    _scene(body=b"kein json"),
    _scene(endpoint="decide", body=b"kein json"),
    # Broken body against unconfigured endpoint: 404, not 400.
    _scene(with_box=False, body=b"\xff", content_type="application/json"),
    # GET /v1/glossary on empty version: [] with 200; without glossary= 404.
    _scene(endpoint="glossary", glossary_file=b""),
    _scene(endpoint="glossary", with_glossary=False),
    _scene(endpoint="glossary", glossary_file=b"!KI = Ki\n"),
    # Collision and broken glossary file on accept: 409.
    _scene(endpoint="decide", glossary_file=FERDIUM,
           body=json.dumps({"decision": "accept",
                            "entry": "Pferd = Pferdium"}).encode()),
    _scene(endpoint="decide", glossary_file=b"Ferdium\n\xff\n",
           body=json.dumps({"decision": "accept",
                            "entry": "Ferdium = Pferdium"}).encode()),
    # A raising seam on both POSTs: 500.
    _scene(glossary_file=b"", body=PROBE_REPORT, raises="_append"),
    _scene(endpoint="decide", box_file=ONE_OPEN, raises="_replace",
           body=json.dumps({"ids": ["m000"],
                            "decision": "reject"}).encode()),
    # The box directory is missing: a real OSError, 500.
    _scene(box_file=NO_FOLDER, body=PROBE_REPORT),
    # With an Authorization header, as an old client would send it.
    _scene(endpoint="open", box_file=ONE_OPEN),
    _scene(endpoint="archive", with_glossary=False, call="positional"),
)

FIXED_HEADERS = (None, "Bearer geheim", "Basic dXNlcjpwYXNz", "Unsinn ;;")


def _with_start_cases(test):
    for i, s in enumerate(FIXED_SCENES):
        test = example(scene=s, header=FIXED_HEADERS[i % len(FIXED_HEADERS)])(test)
    return test


# --- (1) Every endpoint, as the spec says --------------------------------

def _check_scene(basis, scene, header):
    built = _setup(basis, scene)
    before = _snapshot(built.folder)
    response, counters, records = _drive(built, scene, header)

    assert response.status_code not in (401, 403, 422), response.text
    assert built.engine.accesses == [], built.engine.accesses
    endpoint = scene.endpoint
    configured = (built.g if endpoint == "glossary" else built.k) is not None

    if not configured:
        assert response.status_code == 404, response.text
        detail = response.json()["detail"]
        assert response.json() == {"detail": detail}
        flag = "--glossary-file" if endpoint == "glossary" else \
            "--candidates-file"
        assert flag in detail, detail
        assert sum(counters.values()) == 0, counters
        assert records == [], [r.getMessage() for r in records]
        assert _snapshot(built.folder) == before
        return

    if endpoint == "glossary":
        assert response.status_code == 200, response.text
        assert response.json() == [_as_json(e) for e in built.g.entries()]
        for entry in response.json():
            assert set(entry) == {"name", "variants", "literal", "line"}
        return
    if endpoint == "open":
        assert response.status_code == 200, response.text
        assert response.json() == [dataclasses.asdict(m) for m in built.k.pending()]
        return
    if endpoint == "archive":
        assert response.status_code == 200, response.text
        assert response.json() == _json_roundtrip(built.k.archive())
        return

    check = C.check_report if endpoint == "report" else C.check_decision
    try:
        checked = check(scene.body)
    except C.CandidateError as exc:
        assert response.status_code == 400, response.text
        assert response.json() == {"detail": f"candidates: {exc}"}
        assert counters["_append"] == counters["_replace"] == 0, counters
        assert _snapshot(built.folder) == before
        assert _info_candidates(records) == []
        return

    # The oracle: the same function on the same state before the request.
    after = _snapshot(built.folder)
    _restore(built.folder, before)
    error = None
    with _log_records() as records_ref, _seams(scene.raises, scene.error_text), \
            _patched(C, "uuid", _Uuid()):
        try:
            if endpoint == "report":
                host, candidates = checked
                expected = built.k.report(
                    host, candidates, built.g.entries() if built.g else [])
            else:
                expected = built.k.decide(checked)
        except (C.Conflict, OSError) as exc:
            error = exc
    assert _snapshot(built.folder) == after
    assert _info_candidates(records) == _info_candidates(records_ref)
    if isinstance(error, C.Conflict):
        assert response.status_code == 409, response.text
        assert response.json() == {"detail": f"candidates: {error}"}
    elif isinstance(error, OSError):
        assert response.status_code == 500, response.text
        assert response.json() == {"detail": f"candidates: {error}"}
    else:
        assert response.status_code == 200, response.text
        assert response.json() == _json_roundtrip(expected)


@_with_start_cases
@LENIENT
@given(scene=scenes(), header=st.none() | header_values)
def test_every_endpoint_responds_as_specified(basis, scene, header):
    """SA-19 over all axes: app form x header x endpoint x body x
    file glossary (also changed after build) x box state x raising seam.
    Status codes as literals, ``detail`` verbatim, the response of a POST is
    the result of the same function on the same state, and the file state
    afterwards is the same."""
    _check_scene(basis, scene, header)


# --- (2) No endpoint reads the Authorization header ------------------------

@LENIENT
@given(scene=scenes(), headers=st.lists(header_values, min_size=1, max_size=3))
@example(scene=FIXED_SCENES[0], headers=list(FIXED_HEADERS[1:]))
@example(scene=FIXED_SCENES[4], headers=list(FIXED_HEADERS[1:]))
@example(scene=FIXED_SCENES[5], headers=list(FIXED_HEADERS[1:]))
@example(scene=FIXED_SCENES[13], headers=list(FIXED_HEADERS[1:]))
def test_no_endpoint_reads_the_authorization_header(basis, scene, headers):
    """Differential over an axis the code must not know: the same
    scene without header and with every generated ``Authorization`` value gives
    the same status code, media type, body and file state -- never 401/403."""
    built = _setup(basis, scene)
    before = _snapshot(built.folder)
    seen = []
    for header in [None, *headers]:
        _restore(built.folder, before)
        response, _, _ = _drive(built, scene, header)
        assert response.status_code not in (401, 403), (header, response.text)
        assert "www-authenticate" not in response.headers
        assert built.engine.accesses == []
        seen.append((response.status_code,
                     response.headers.get("content-type"), response.content,
                     _snapshot(built.folder)))
    assert all(g == seen[0] for g in seen), seen


# --- (3) Without candidates= byte-for-byte as before --------------------------

class _Clock:
    """Patched clock for ``server.time``: ``perf_counter`` advances by one
    second per call, ``time`` stands still (under the real clock, so that
    ``_expire`` does not let anything expire)."""

    def __init__(self):
        self.state = 0.0

    def perf_counter(self):
        self.state += 1.0
        return self.state

    def time(self):
        return 1_700_000_000.0


@contextlib.contextmanager
def _previous_seams(folder):
    """Clock, UUID and ``Job.created`` patched, ``audio.decode`` without ffmpeg,
    uploads under ``tmp_path``."""
    real = server.Job
    counter = itertools.count()

    def _fixed_job(**kw):
        return real(**{**kw, "created": 1_700_000_000.0})

    def _upload(file):
        path = folder / f"upload-{next(counter)}.bin"
        path.write_bytes(file.file.read())
        return path

    uuid = SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="0" * 32))
    with _patched(server, "time", _Clock()), _patched(server, "uuid", uuid), \
            _patched(server, "Job", _fixed_job), \
            _patched(server, "_save_upload", _upload), \
            _patched(server.audio, "decode",
                     lambda path: np.zeros(SR, dtype=np.float32)):
        yield


def _previous_responses(client, engine, *, fmt, language, param, date, prefix):
    q = {} if param is None else {"glossary": param}
    sequence = [client.get("/health"),
                client.post("/v1/audio/transcriptions",
                            files={"file": ("a.wav", b"stub")},
                            data={"language": language, "response_format": fmt},
                            params=q),
                client.post("/v1/audio/stream", content=b"\0\0" * 8,
                            params={**q, "language": language,
                                    "response_format": fmt}),
                client.post("/v1/jobs", files={"file": ("sitzung.m4a", b"x")},
                            data={"language": language, "date": date,
                                  "prefix": prefix}, params=q),
                client.get("/v1/jobs")]
    for jid in list(engine.jobs):
        sequence += [client.get(f"/v1/jobs/{jid}"),
                     client.get(f"/v1/jobs/{jid}/result"),
                     client.delete(f"/v1/jobs/{jid}")]
        job = engine.jobs[jid]
        job.status, job.markdown, job.merged = "done", "# Sitzung\n", []
        sequence += [client.get(f"/v1/jobs/{jid}/result"),
                     client.get(f"/v1/jobs/{jid}/result", params={"format": "json"}),
                     client.delete(f"/v1/jobs/{jid}"),
                     client.get(f"/v1/jobs/{jid}")]
    sequence.append(client.get("/v1/jobs/unknown"))
    return [(a.status_code, a.headers.get("content-type"), a.content)
            for a in sequence]


@LENIENT
@given(texts=st.lists(word, max_size=4),
       fmt=st.sampled_from(("json", "text", "verbose_json", "unknown")),
       language=st.sampled_from(("de", "en")),
       param=st.sampled_from((None, "", "Berly = Berli", "= a")),
       date=st.sampled_from(("2026-11-15", "kein-datum")),
       prefix=st.sampled_from(("", "p_")),
       file=st.sampled_from((None, b"", b"Ferdium = Pferdium\n", b"= a\n")))
def test_without_box_previous_responses_are_byte_identical(
        basis, texts, fmt, language, param, date, prefix, file):
    """SA-19, differential: the same sequence of requests to ``/health``, the
    three POSTs and the job paths responds in the app WITHOUT the new parameter
    and in the app with ``candidates=None`` (keyword and positional)
    byte-for-byte identical -- with and without file glossary."""
    from fastapi.testclient import TestClient

    folder = basis / f"d{next(_COUNTER)}"
    folder.mkdir()
    segments = [T.TranscriptSegment(float(i), i + 0.5, t)
                for i, t in enumerate(texts)]
    g = None
    if file is not None:
        (folder / "glossary.txt").write_bytes(file)
        with _log_records():
            g = G.FileGlossary(folder / "glossary.txt")
    seen = {}
    for form in ("without", "keyword", "positional"):
        engine = _Engine(segments)
        if form == "without":
            app = server.create_app(engine) if g is None else \
                server.create_app(engine, glossary=g)
        elif form == "keyword":
            app = server.create_app(engine, glossary=g, candidates=None)
        else:
            app = server.create_app(engine, g, None)
        with _previous_seams(folder), _log_records():
            seen[form] = _previous_responses(
                TestClient(app), engine, fmt=fmt, language=language, param=param,
                date=date, prefix=prefix)
    assert seen["keyword"] == seen["without"]
    assert seen["positional"] == seen["without"]
    # Anchors (per SA-7): /health is 200, the unknown job 404.
    assert seen["without"][0][0] == 200
    assert seen["without"][-1][0] == 404


# --- (4) main() and _build_parser (SA-20) ------------------------------------

_REAL_BOX = inspect.signature(C.CandidateBox)
_REAL_FILE = inspect.signature(G.FileGlossary)


@contextlib.contextmanager
def _main_env():
    """``main()`` without process start, model and port: ``server.Engine``,
    ``server.create_app``, ``candidates.Box``, ``G.FileGlossary``,
    ``uvicorn.run`` and ``logging.basicConfig`` are stubs with ONE
    log, and every one records ALL arguments."""
    log = []

    class _EngineStub:
        def __init__(self, *args, **kw):
            log.append(("Engine", self, args, kw))

    class _BoxStub:
        def __init__(self, *args, **kw):
            log.append(("CandidateBox", self, args, kw))

    class _FileStub:
        def __init__(self, *args, **kw):
            log.append(("FileGlossary", self, args, kw))

    app = object()

    def _factory(*args, **kw):
        log.append(("create_app", app, args, kw))
        return app

    class _Uvicorn:
        def run(self, *args, **kw):
            log.append(("uvicorn", None, args, kw))

    def _basic(*args, **kw):
        log.append(("basicConfig", None, args, kw))

    uvicorn = _Uvicorn()
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(server, "Engine", _EngineStub))
        stack.enter_context(_patched(server, "create_app", _factory))
        stack.enter_context(_patched(C, "CandidateBox", _BoxStub))
        stack.enter_context(_patched(G, "FileGlossary", _FileStub))
        stack.enter_context(_patched(logging, "basicConfig", _basic))
        stack.enter_context(_module("uvicorn", uvicorn))
        if hasattr(server, "uvicorn"):
            stack.enter_context(_patched(server, "uvicorn", uvicorn))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        yield log


# No leading "-": the path stands as its own token behind the flag,
# and argparse reads "-_" as an option (docs/architecture/testing.md, 2026-10-06).
paths = st.text(alphabet="abc/._-", min_size=1, max_size=20).filter(
    lambda p: not p.startswith("-"))


@LENIENT
@given(gf=st.none() | st.just("") | paths, cf=st.none() | st.just("") | paths,
       host=st.from_regex(r"[0-9a-z.]{1,12}", fullmatch=True),
       port=st.integers(1, 65535), threads=st.integers(1, 64),
       device=st.sampled_from(("auto", "cuda", "cpu")),
       engine_name=st.sampled_from(server.ENGINES))
@example(gf=None, cf=None, host="0.0.0.0", port=9001, threads=4,
         device="auto", engine_name="faster-whisper")
@example(gf="/var/lib/sttich/glossary.txt", cf=None, host="0.0.0.0",
         port=9001, threads=8, device="auto", engine_name="faster-whisper")
@example(gf="/var/lib/sttich/glossary.txt",
         cf="/srv/sttich/kandidaten/candidates.jsonl", host="0.0.0.0",
         port=9001, threads=8, device="auto", engine_name="faster-whisper")
@example(gf=None, cf="k.jsonl", host="127.0.0.1", port=8932, threads=4,
         device="cpu", engine_name="parakeet")
def test_main_passes_exactly_the_given_flags(gf, cf, host, port,
                                              threads, device,
                                              engine_name):
    """SA-20: ``basicConfig`` (INFO, ``%(name)s``) first, then the engine;
    a ``Box(cf, glossary_path=gf or None)`` exactly with non-empty
    ``--candidates-file``, a ``FileGlossary(gf)`` exactly with non-empty
    ``--glossary-file``; ``create_app`` gets EXACTLY the engine as the only
    positional argument and EXACTLY the keywords of the given
    flags -- never an explicit ``None``."""
    argv = ["--host", host, "--port", str(port), "--threads", str(threads),
            "--device", device, "--engine", engine_name]
    if gf is not None:
        argv += ["--glossary-file", gf]
    if cf is not None:
        argv += ["--candidates-file", cf]
    with _main_env() as log:
        assert server.main(argv) == 0
    names = [e[0] for e in log]
    assert names[:2] == ["basicConfig", "Engine"], names
    assert names[-2:] == ["create_app", "uvicorn"], names
    expected = (["FileGlossary"] if gf else []) + (["CandidateBox"] if cf else [])
    assert sorted(names[2:-2]) == sorted(expected), names

    _, _, b_args, b_kw = log[0]
    assert b_args == () and b_kw.get("level") == logging.INFO, b_kw
    assert "%(name)s" in b_kw.get("format", ""), b_kw

    engine = log[1][1]
    built = {e[0]: e for e in log[2:-2]}
    _, app, c_args, c_kw = log[-2]
    assert len(c_args) == 1 and c_args[0] is engine, c_args
    expected_kw = {}
    if gf:
        _, file_obj, d_args, d_kw = built["FileGlossary"]
        binding = _REAL_FILE.bind(*d_args, **d_kw)
        assert binding.arguments == {"path": gf}, binding.arguments
        expected_kw["glossary"] = file_obj
    if cf:
        _, box_obj, k_args, k_kw = built["CandidateBox"]
        binding = _REAL_BOX.bind(*k_args, **k_kw)
        binding.apply_defaults()
        assert binding.arguments["path"] == cf, binding.arguments
        assert binding.arguments["glossary_path"] == (gf or None), \
            binding.arguments
        assert binding.arguments["guard"] is guard.check, binding.arguments
        expected_kw["candidates"] = box_obj
    assert set(c_kw) == set(expected_kw), c_kw
    for name, value in expected_kw.items():
        assert c_kw[name] is value, (name, c_kw)

    _, _, u_args, u_kw = log[-1]
    assert u_args == (app,), u_args
    assert u_kw == {"host": host, "port": port, "log_level": "info"}, u_kw


@given(flag=st.sampled_from(("--token-file-melden", "--token-file-pflegen")),
       value=paths, with_box=st.booleans())
@example(flag="--token-file-melden", value="x", with_box=False)
def test_there_is_no_token_flag(flag, value, with_box):
    """SA-20: the flags of the retracted second cut are
    unknown -- argparse exits with code 2, in the parser and in ``main()``, and
    ``main()`` builds nothing in the process."""
    argv = [flag, value] + (["--candidates-file", "k.jsonl"] if with_box
                            else [])
    with contextlib.redirect_stderr(io.StringIO()), \
            pytest.raises(SystemExit) as parser_exit:
        server._build_parser().parse_args(argv)
    assert parser_exit.value.code == 2
    with _main_env() as log, \
            pytest.raises(SystemExit) as main_exit:
        server.main(argv)
    assert main_exit.value.code == 2
    assert [e[0] for e in log if e[0] != "basicConfig"] == [], log


# The flags of _build_parser as literals: (options, default, choices,
# type) per dest -- the previous ones verbatim, plus --candidates-file.
FLAGS = {
    "host": (["--host"], "0.0.0.0", None, None),
    "port": (["--port"], 9001, None, int),
    "compute_type": (["--compute-type"], "int8", None, None),
    "threads": (["--threads"], 4, None, int),
    "device": (["--device"], "auto", ("auto", "cuda", "cpu"), None),
    "engine": (["--engine"], "faster-whisper", server.ENGINES, None),
    "glossary_file": (["--glossary-file"], None, None, None),
    "candidates_file": (["--candidates-file"], None, None, None),
}


@given(path=paths)
def test_contract_parser_knows_candidates_file_and_leaves_the_rest(path):
    """Interface contract: ``--candidates-file`` (dest ``candidates_file``,
    default ``None``, no type, no choices); every previous flag
    verbatim; without the flag ``None``, with it exactly the path."""
    parser = server._build_parser()
    actual = {a.dest: (a.option_strings, a.default, a.choices, a.type)
              for a in parser._actions if a.dest != "help"}
    assert actual == FLAGS, actual
    assert parser.parse_args([]).candidates_file is None
    assert parser.parse_args(["--candidates-file", path]).candidates_file == path


# --- (5) Contract: routes, handler kind, schema --------------------------------

ROUTES = (
    ("/v1/glossary", "GET", False, {"200", "404"}),
    ("/v1/glossary/candidates", "GET", False, {"200", "404"}),
    ("/v1/glossary/candidates", "POST", True, {"200", "400", "404", "500"}),
    ("/v1/glossary/candidates/decide", "POST", True,
     {"200", "400", "404", "409", "500"}),
    ("/v1/glossary/candidates/archive", "GET", False, {"200", "404"}),
    ("/v1/glossary/replacements", "GET", False, {"200", "404"}),
)


@pytest.mark.parametrize("form", ("one", "glossary", "box"))
def test_contract_the_six_routes_are_always_registered(basis, form):
    """No conditional registration: even ``create_app(engine)`` has all
    five; the POST handlers are ``async def``, the GET handlers ``sync def``;
    the schema names per path the error codes and never 401/403."""
    folder = basis / f"v{next(_COUNTER)}"
    folder.mkdir()
    with _log_records():
        if form == "one":
            app = server.create_app(_Engine())
        elif form == "glossary":
            app = server.create_app(
                _Engine(), glossary=G.FileGlossary(folder / "g.txt"))
        else:
            app = server.create_app(
                _Engine(), candidates=C.CandidateBox(folder / "k.jsonl"))
    kind = {(r.path, m): inspect.iscoroutinefunction(r.endpoint)
           for r in app.routes for m in (getattr(r, "methods", None) or ())}
    schema = app.openapi()["paths"]
    for path, method, async_, codes in ROUTES:
        assert kind.get((path, method)) is async_, (path, method, kind)
        responses = set(schema[path][method.lower()]["responses"])
        assert codes <= responses, (path, method, responses)
        assert not {"401", "403"} & responses, (path, method, responses)
    # The previous paths remain in the schema.
    for path in ("/health", "/v1/audio/transcriptions", "/v1/audio/stream",
                 "/v1/jobs", "/v1/jobs/{job_id}", "/v1/jobs/{job_id}/result"):
        assert path in schema, sorted(schema)


@pytest.mark.parametrize("fmt", ("json", "verbose_json"))
def test_dictation_and_stream_record_replacements_once(basis, fmt):
    """One line per replacement, also with ``verbose_json`` (which replaces
    per segment a second time); the endpoint shows pair and count."""
    from fastapi.testclient import TestClient

    folder = basis / f"v{next(_COUNTER)}"
    folder.mkdir()
    (folder / "g.txt").write_text("Ferdium = Pferdium\n", encoding="utf-8")
    segments = [T.TranscriptSegment(0.0, 1.0, "ich starte Pferdium")]
    client = TestClient(server.create_app(
        _Engine(segments), G.FileGlossary(folder / "g.txt"),
        C.CandidateBox(folder / "k.jsonl", glossary_path=folder / "g.txt")))
    with _previous_seams(folder):
        assert client.post("/v1/audio/transcriptions",
                           files={"file": ("a.wav", b"stub")},
                           data={"response_format": fmt}).status_code == 200
        assert client.post("/v1/audio/stream", content=b"\0\0" * 8,
                           params={"response_format": fmt}).status_code == 200
    (pair,) = client.get("/v1/glossary/replacements").json()
    assert (pair["heard"], pair["name"], pair["count"], pair["current"]) == (
        "Pferdium", "Ferdium", 2, True)


def test_contract_create_app_has_three_parameters():
    sig = inspect.signature(server.create_app)
    assert list(sig.parameters) == ["engine", "glossary", "candidates"], sig
    for name in sig.parameters:
        assert sig.parameters[name].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert sig.parameters["glossary"].default is None
    assert sig.parameters["candidates"].default is None


# --- (6) The examples as sequences (goal.examples) ----------------------------

def _example_state(basis, glossary_text, *, with_glossary=True, gpath=True):
    from fastapi.testclient import TestClient

    folder = basis / f"b{next(_COUNTER)}"
    folder.mkdir()
    file = folder / "glossary.txt"
    if glossary_text is not None:
        file.write_text(glossary_text, encoding="utf-8")
    with _log_records():
        g = G.FileGlossary(file) if with_glossary else None
        k = C.CandidateBox(folder / "candidates.jsonl",
                     glossary_path=file if gpath else None, clock=lambda: CLOCK)
    engine = _Engine()
    app = server.create_app(engine, glossary=g, candidates=k) if g else \
        server.create_app(engine, candidates=k)
    return SimpleNamespace(folder=folder, file=file, g=g, k=k, engine=engine,
                           client=TestClient(app))


def test_example_operations_probe_report_and_decide(basis):
    """operations.md, probe: with ``Ferdium = Pferdium`` in the file comes
    ``covered``, without ``reported`` with ``count`` 1 and on the second time 2;
    ``decide`` with ``accept`` writes the line to the end of the file and
    moves the message to the archive; ``GET /v1/glossary`` shows the entry,
    ``GET .../archive`` the decision. Spelled-out expectation."""
    with_g = _example_state(basis, "Ferdium = Pferdium\n")
    with _log_records():
        response = with_g.client.post("/v1/glossary/candidates", content=PROBE_REPORT)
    assert response.status_code == 200, response.text
    assert response.json() == [{"heard": "Pferdium", "status": "covered",
                                "replaced": "Ferdium"}]
    assert with_g.client.get("/v1/glossary/candidates").json() == []

    without = _example_state(basis, "Berly = Berli\n")
    with _log_records():
        first = without.client.post("/v1/glossary/candidates", content=PROBE_REPORT)
        second = without.client.post("/v1/glossary/candidates", content=PROBE_REPORT)
    assert first.status_code == 200 and second.status_code == 200
    [e1], [e2] = first.json(), second.json()
    assert (e1["status"], e1["count"]) == ("reported", 1), e1
    assert (e2["status"], e2["count"]) == ("reported", 2), e2
    assert e1["heard"] == "Pferdium" and e1["id"] != e2["id"]
    open_resp = without.client.get("/v1/glossary/candidates")
    assert open_resp.status_code == 200
    assert [m["id"] for m in open_resp.json()] == [e1["id"], e2["id"]]
    assert list(open_resp.json()[0]) == list(C.FIELDS)
    assert open_resp.json()[0]["host"] == "desktop"
    assert open_resp.json()[0]["context"] == "Chat-App einrichten"

    with _log_records():
        decided = without.client.post(
            "/v1/glossary/candidates/decide",
            content=json.dumps({"ids": [e1["id"]], "decision": "accept",
                                "entry": "Ferdium = Pferdium"}).encode())
    assert decided.status_code == 200, decided.text
    assert decided.json() == {"decision": "accept",
                              "archived": [e1["id"]], "unknown": [],
                              "line": "Ferdium = Pferdium",
                              "written": True}
    assert without.file.read_text(encoding="utf-8") == \
        "Berly = Berli\nFerdium = Pferdium\n"
    glossary_now = without.client.get("/v1/glossary")
    assert glossary_now.status_code == 200
    assert glossary_now.json() == [
        {"name": "Berly", "variants": ["Berli"], "literal": [False, False],
         "line": 1},
        {"name": "Ferdium", "variants": ["Pferdium"], "literal": [False, False],
         "line": 2}]
    archive = without.client.get("/v1/glossary/candidates/archive")
    assert archive.status_code == 200
    [entry] = archive.json()
    assert list(entry) == list(C.FIELDS + C.DECISION_FIELDS)
    assert (entry["id"], entry["decision"], entry["entry"]) == \
        (e1["id"], "accept", "Ferdium = Pferdium")
    assert [m["id"] for m in
            without.client.get("/v1/glossary/candidates").json()] == [e2["id"]]
    # After accepting the same message is covered.
    with _log_records():
        afterwards = without.client.post("/v1/glossary/candidates", content=PROBE_REPORT)
    assert afterwards.json() == [{"heard": "Pferdium", "status": "covered",
                                  "replaced": "Ferdium"}]
    assert without.engine.accesses == []


def test_example_without_candidates_file_the_four_endpoints_are_404(basis):
    """operations.md: started without ``--candidates-file``, the four
    candidate endpoints answer 404 -- even with a broken body; ``GET /v1/glossary``
    answers with ``--glossary-file`` 200."""
    from fastapi.testclient import TestClient

    folder = basis / f"b{next(_COUNTER)}"
    folder.mkdir()
    (folder / "glossary.txt").write_text("Ferdium = Pferdium\n", encoding="utf-8")
    with _log_records():
        g = G.FileGlossary(folder / "glossary.txt")
    engine = _Engine()
    client = TestClient(server.create_app(engine, glossary=g))
    with _log_records() as records, _seams() as counters:
        responses = [client.get("/v1/glossary/candidates"),
                     client.post("/v1/glossary/candidates", content=b"{"),
                     client.post("/v1/glossary/candidates/decide", content=b"{"),
                     client.get("/v1/glossary/candidates/archive")]
        glossary_response = client.get("/v1/glossary")
    for response in responses:
        assert response.status_code == 404, response.text
        assert "--candidates-file" in response.json()["detail"]
    assert glossary_response.status_code == 200
    assert glossary_response.json() == [{"name": "Ferdium",
                                         "variants": ["Pferdium"],
                                         "literal": [False, False], "line": 1}]
    assert sum(counters.values()) == 0, counters
    assert [r for r in records if r.name == LOG_CANDIDATES] == []
    assert sorted(os.listdir(folder)) == ["glossary.txt"]
    assert engine.accesses == []


def test_example_glossary_empty_new_and_literal(basis):
    """server-api.md: ``GET /v1/glossary`` on an empty version is ``[]`` with
    200, no 404; after a change of the file the new version; the ``!``
    stands as ``literal``, not as a character; a broken file leaves the
    last good one standing; without ``glossary=`` 404 with ``--glossary-file``."""
    built = _example_state(basis, "")
    empty = built.client.get("/v1/glossary")
    assert (empty.status_code, empty.json()) == (200, [])
    _write(built.file, "!KI = Ki, !ki\n".encode("utf-8"))
    new = built.client.get("/v1/glossary")
    assert new.status_code == 200
    assert new.json() == [{"name": "KI", "variants": ["Ki", "ki"],
                           "literal": [True, False, True], "line": 1}]
    with _log_records():
        _write(built.file, b"= a\n")
        broken = built.client.get("/v1/glossary")
    assert (broken.status_code, broken.json()) == (200, new.json())

    without = _example_state(basis, "Ferdium = Pferdium\n", with_glossary=False)
    response = without.client.get("/v1/glossary")
    assert response.status_code == 404
    assert "--glossary-file" in response.json()["detail"]


def test_example_accept_without_glossary_file_is_409_and_no_json_400(basis):
    """server-api.md: accept without ``--glossary-file`` (box without
    ``glossary_path``) is 409 with ``candidates: <message>``, nothing
    written; a body that is not JSON is 400, never 422."""
    built = _example_state(basis, None, with_glossary=False, gpath=False)
    (built.folder / "candidates.jsonl").write_bytes(ONE_OPEN)
    before = _snapshot(built.folder)
    body = json.dumps({"ids": ["m000"], "decision": "accept",
                       "entry": "Ferdium = Pferdium"}).encode()
    with _log_records():
        response = built.client.post("/v1/glossary/candidates/decide", content=body)
    assert response.status_code == 409, response.text
    assert response.json()["detail"].startswith("candidates: ")
    assert _snapshot(built.folder) == before
    for path in ("/v1/glossary/candidates", "/v1/glossary/candidates/decide"):
        broken = built.client.post(path, content=b"kein json",
                                   headers={"Content-Type": "application/json"})
        assert broken.status_code == 400, broken.text
        assert broken.json()["detail"].startswith("candidates: ")
    assert _snapshot(built.folder) == before


def test_example_patched_seams_are_actually_patched_here():
    """Counter-test of the tools, not of the code: the engine stub raises
    on an eighth name, the patched id sequence delivers 12 hex characters."""
    engine = _Engine()
    with pytest.raises(AssertionError):
        engine.engine
    assert engine.accesses == ["engine"]
    sequence = _Uuid()
    assert sequence.uuid4().hex[:12] == "000000000001"
