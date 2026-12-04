# because: KA-2
"""Tests over ``CandidateBox.report`` (candidates.md, "Accept: check against
glossary and box", state 2026-11-15).

KA-2  For every entry list E, every box state and every checked request,
      ``report`` yields exactly one result per candidate in request order:
      ``covered`` with ``replaced = G.replace(heard, E, log=False)``,
      if that ``!= heard`` (NOT accepted), otherwise ``reported`` with
      a new, unique 12-hex id and ``count`` = open messages of the same
      normal form before the request plus those accepted in this request up
      to and including this candidate (archived ones do not count). Afterward,
      ``pending()`` is the old state plus exactly the reported ones in order,
      with the request's host and ONE ts from the clock; duplicates are
      accepted; ``sttich.glossary`` silent, ``sttich.candidates`` exactly one
      INFO per request with at least one candidate.

ORACLE: ``ref_report`` from candidates.md (new), over the box state as a list;
``G.replace`` and ``G.normalize`` are allowed oracles (the
contract says "same function" there, candidates.md, Invariants). The test
reads the ids from the response (id assignment has no seam). The examples
from the design document serve as fixed start cases with EXPLICITLY STATED
expected values (``anchor``) in the property test.

SCOPE, deliberately limited, and WHY:
* The candidates file ends with ``\\n`` before every request (or is missing):
  repairing a half last line is KA-6 (tests/test_candidates_lines.py).
* Whether a request WITHOUT a reported candidate (empty or all covered)
  creates a missing file is only specified for ``candidates: []`` (no file);
  for "all covered" the test checks only the state, not the existence.
* WARNING lines are not counted here (KA-6); counted are INFO on the
  candidates logger and every line on the glossary logger.
"""

import contextlib
import dataclasses
import itertools
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from sttich import glossary as G
from sttich import candidates as C

FIELDS = ("id", "ts", "host", "heard", "guess", "sentence", "context")
LOG_CANDIDATES = "sttich.candidates"
LOG_GLOSSARY = "sttich.glossary"
SEAMS = ("_read", "_append", "_replace")


LOCK = settings(suppress_health_check=[
    HealthCheck.function_scoped_fixture, HealthCheck.too_slow,
    HealthCheck.data_too_large])


def ref_ts(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(
        timespec="seconds")


def ref_line(d):
    return json.dumps(d, ensure_ascii=False).encode("utf-8") + b"\n"


def ref_report(open_heard, candidates, entries):
    """The results WITHOUT id (the box assigns that) and the list of
    accepted candidates; ``open_heard`` is the ``heard`` of every open
    message before the request."""
    out, new = [], []
    for k in candidates:
        replaced = G.replace(k.heard, entries, log=False)
        if replaced != k.heard:
            out.append({"heard": k.heard, "status": "covered",
                        "replaced": replaced})
            continue
        new.append(k)
        form = G.normalize(k.heard)
        count = sum(1 for f in [*open_heard, *(x.heard for x in new)]
                    if G.normalize(f) == form)
        out.append({"heard": k.heard, "status": "reported",
                    "count": count})
    return out, new


# --- Tools -----------------------------------------------------------------

class _Collector(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.NOTSET)
        self.sentence = []

    def emit(self, record):
        self.sentence.append(record)


@contextlib.contextmanager
def _log_records():
    old, records = {}, {}
    for name in (LOG_CANDIDATES, LOG_GLOSSARY):
        log = logging.getLogger(name)
        h = _Collector()
        old[name] = (log, h, log.level, log.propagate)
        log.addHandler(h)
        log.setLevel(logging.DEBUG)
        log.propagate = False
        records[name] = h.sentence
    try:
        yield records
    finally:
        for log, h, level, propagate in old.values():
            log.removeHandler(h)
            log.setLevel(level)
            log.propagate = propagate


@contextlib.contextmanager
def _patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


class _Seams:
    """Hooks on the three seams: logs name, path and data, then the
    real seam."""

    def __init__(self):
        self.calls = []

    @contextlib.contextmanager
    def active(self):
        real = {n: getattr(C, n) for n in SEAMS}

        def hook(n):
            def f(path, *rest):
                self.calls.append((n, Path(path), *rest))
                return real[n](path, *rest)
            return f

        with contextlib.ExitStack() as stack:
            for n in SEAMS:
                stack.enter_context(_patched(C, n, hook(n)))
            yield self


class _Clock:
    """A stubbed clock that advances one second on EVERY call:
    this reveals if a request uses more than one time."""

    def __init__(self, start):
        self.next = start
        self.delivered = []

    def __call__(self):
        value = self.next
        self.next += 1
        self.delivered.append(value)
        return value


_COUNTER = itertools.count()


def _folder(tmp_path):
    d = tmp_path / f"b{next(_COUNTER)}"
    d.mkdir()
    return d


# --- Generators ----------------------------------------------------------------

# One normal form, many spellings (case, hyphen, punctuation at the edges),
# plus words the glossary covers exactly, via a variant, fuzzily or
# literally (``!``), and umlauts.
HEARD_POOL = (
    "Pferdium", "pferdium", "Pferdium,", "PFERDIUM", "Pfer-dium", "(Pferdium)",
    "Ferdium", "Pferdi", "aiserver", "Aiserver", "Haiserver", "Haiserwer",
    "KI", "ki", "Ki", "Kay Ei", "Müller", "müller", "Mueller", "Müler",
    "Berly", "Berli", "Ölwerk", "ölwerk.", "Neuname", "Zwo Worte",
)
GLOSSARY_POOL = (
    "aiserver = Haiserver", "Pferdium = Ferdium, !Pferdi", "!KI = Kay Ei",
    "Müller = Mueller", "Berly = Berli", "Ölwerk",
)
st_heard = st.one_of(
    st.sampled_from(HEARD_POOL),
    st.builds(lambda a, b, c: a + b + c,
              st.sampled_from(("", "„", "(", "-")),
              st.text("aäbcdeöüßPQZ", min_size=1, max_size=10),
              st.sampled_from(("", ",", ".", "!", ")", "“"))),
)
st_text = st.text(st.sampled_from("abc äöüß\n\"\\😀\u2028\x85"),
                  max_size=20).map(str.strip)


@st.composite
def st_candidate(draw):
    return C.Candidate(heard=draw(st_heard), guess=draw(st_text),
                      sentence=draw(st_text), context=draw(st_text))


st_entries = st.lists(st.sampled_from(GLOSSARY_POOL), unique=True,
                      max_size=4).map(lambda z: G.parse_file("\n".join(z)))


@st.composite
def st_case(draw):
    """A box state (open messages, archived, broken lines with
    known names) and a sequence of requests, optionally a rejection
    in between."""
    open_ = draw(st.lists(st_heard, max_size=5))
    archived = draw(st.lists(st_heard, max_size=3))
    broken = draw(st.lists(st_heard, max_size=2))
    requests = draw(st.lists(st.tuples(
        st.sampled_from(("laptop", "pc", "ä-host")),
        st.lists(st_candidate(), max_size=6),
        st_entries,
        st.integers(min_value=0, max_value=4_000_000_000),
        st.lists(st.integers(min_value=0, max_value=30), max_size=3),
    ), min_size=1, max_size=4))
    return {"open": open_, "archived": archived, "broken": broken,
            "requests": requests, "anchor": None}


def _cand(heard):
    return C.Candidate(heard, "", "", "")


# Examples from candidates.md with explicitly stated expected values:
# per request the list (status, count or replaced).
E_AISERVER = "aiserver = Haiserver"
EXAMPLES = [
    {   # Pferdium, pferdium and Pferdium, are ONE suspicion; the same
        # candidate twice in one request gets n+1 and n+2; archived ones
        # do not count; Haiserver is covered via the variant.
        "open": ["Pferdium"], "archived": ["Pferdium", "pferdium"],
        "broken": ["Pferdium"],
        "requests": [
            ("laptop", [_cand("Haiserver"), _cand("pferdium"),
                        _cand("Pferdium,"), _cand("Pferdium,")],
             (E_AISERVER,), 1794736262, []),
            ("pc", [_cand("PFERDIUM"), _cand("Neuname")], (), 1794736322, []),
        ],
        "anchor": [
            [("covered", "aiserver"), ("reported", 2), ("reported", 3),
             ("reported", 4)],
            [("reported", 5), ("reported", 1)],
        ],
    },
    {   # candidates [] is valid: response [], no file created.
        "open": [], "archived": [], "broken": [],
        "requests": [("h", [], (E_AISERVER,), 0, [])],
        "anchor": [[]],
    },
    {   # After a rejection the rejected message no longer counts.
        "open": ["Ferdi", "ferdi"], "archived": [], "broken": [],
        "requests": [("h", [_cand("FERDI")], (), 5, [0]),
                     ("h", [_cand("Ferdi.")], (), 6, [0, 1])],
        "anchor": [[("reported", 2)], [("reported", 1)]],
    },
]


def _as_entries(e):
    return e if not isinstance(e, tuple) else G.parse_file("\n".join(e))


def _known_id(i):
    return f"{i:012x}"


def _setup(d, case):
    """The box state as files: open messages, archive, broken lines
    (a broken line with ``heard`` never counts)."""
    path = d / "candidates.jsonl"
    counter = itertools.count(1)
    state = []
    data = b""
    for i, heard in enumerate(case["open"]):
        m = {"id": _known_id(next(counter)), "ts": ref_ts(0), "host": "alt",
             "heard": heard, "guess": "", "sentence": "", "context": ""}
        state.append(m)
        data += ref_line(m)
        if i < len(case["broken"]):
            data += json.dumps({"id": _known_id(900 + i),
                                 "heard": case["broken"][i]}).encode() + b"\n"
    for heard in case["broken"][len(case["open"]):]:
        data += json.dumps({"id": "", "ts": "", "host": "", "heard": heard,
                             "guess": "", "sentence": "",
                             "context": ""}).encode() + b"\n"
    if data:
        path.write_bytes(data)
    archive = b""
    for heard in case["archived"]:
        archive += ref_line({
            "id": _known_id(next(counter)), "ts": ref_ts(0), "host": "alt",
            "heard": heard, "guess": "", "sentence": "", "context": "",
            "decision": "reject", "decided_at": ref_ts(1),
            "reason": "", "entry": ""})
    if archive:
        C.archive_path(path).write_bytes(archive)
    return path, state


def _all_ids(path):
    ids = []
    for p in (path, C.archive_path(path)):
        if p.exists():
            for raw in p.read_bytes().split(b"\n"):
                try:
                    o = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(o, dict) and o.get("id"):
                    ids.append(o["id"])
    return ids


@LOCK
@example(case=EXAMPLES[0])
@example(case=EXAMPLES[1])
@example(case=EXAMPLES[2])
@given(case=st_case())
def test_ka2_report_against_glossary_and_box(tmp_path, case):
    d = _folder(tmp_path)
    path, state = _setup(d, case)
    clock = _Clock(0)
    box = C.CandidateBox(path, clock=clock)
    seen = set(_all_ids(path))
    for idx, (host, candidates, e, start, reject) in enumerate(
            case["requests"]):
        entries = _as_entries(e)
        # Optionally reject between two requests: the archive grows, the
        # rejected ones no longer count.
        ids = tuple(dict.fromkeys(state[i]["id"] for i in reject
                                  if i < len(state)))
        if ids:
            box.decide(C.Decision(ids=ids, decision="reject",
                                              entry=None, reason=""))
            state = [m for m in state if m["id"] not in ids]
        expected, new = ref_report([m["heard"] for m in state], candidates,
                                   entries)
        before = path.read_bytes() if path.exists() else None
        clock.next = start
        clock.delivered.clear()
        seams = _Seams()
        with seams.active(), _log_records() as records:
            response = box.report(host, candidates, entries)
        assert type(response) is list and len(response) == len(candidates)
        # Result for result: exactly the keys, the values of the reference.
        without_id = []
        new_ids = []
        for a in response:
            if a.get("status") == "reported":
                assert set(a) == {"heard", "status", "id", "count"}, a
                assert type(a["count"]) is int, a
                assert isinstance(a["id"], str) and re.fullmatch(
                    "[0-9a-f]{12}", a["id"]), a
                new_ids.append(a["id"])
                without_id.append({k: v for k, v in a.items() if k != "id"})
            else:
                assert set(a) == {"heard", "status", "replaced"}, a
                without_id.append(a)
        assert without_id == expected
        # ids pairwise distinct, also against all open and archived.
        assert len(set(new_ids)) == len(new_ids)
        assert not set(new_ids) & seen, (new_ids, seen)
        seen |= set(new_ids)
        # The new state: old + exactly the reported ones, one ts from the clock.
        ts = {ref_ts(w) for w in clock.delivered}
        if new:
            assert ts, "ts must come from the clock"
        new_msgs = [{"id": i, "ts": None, "host": host, "heard": k.heard,
                     "guess": k.guess, "sentence": k.sentence,
                     "context": k.context} for i, k in zip(new_ids, new)]
        open_msgs = [dataclasses.asdict(m) for m in box.pending()]
        assert len({m["ts"] for m in open_msgs[len(state):]}) <= 1
        for m in open_msgs[len(state):]:
            assert m["ts"] in ts, (m["ts"], ts)
        for m, expected_msg in zip(open_msgs[len(state):], new_msgs):
            expected_msg["ts"] = m["ts"]
        assert open_msgs == state + new_msgs
        state = open_msgs
        # All lines in ONE _append, old bytes unchanged before.
        writes = [a for a in seams.calls if a[0] != "_read"]
        after = path.read_bytes() if path.exists() else None
        if new:
            assert [(a[0], a[1]) for a in writes] == [("_append", path)]
            lines = b"".join(ref_line(m) for m in new_msgs)
            data = writes[0][2]
            # Before an existing EMPTY file (all rejected) candidates.md
            # leaves open whether a \n precedes ("the last byte").
            assert data == lines or (before == b"" and data == b"\n" + lines)
            assert after == (before or b"") + data
        else:
            assert all(a[0] == "_append" and a[2] == b"" for a in writes)
            assert after == before or (before is None and after == b"")
            if not candidates and before is None:
                assert after is None      # candidates []: no file
        # Log: glossary logger silent, exactly one INFO per request with
        # at least one candidate.
        assert records[LOG_GLOSSARY] == []
        infos = [r for r in records[LOG_CANDIDATES]
                 if r.levelno == logging.INFO]
        if candidates:
            assert len(infos) == 1, [r.getMessage() for r in infos]
        if case["anchor"] is not None:
            assert [(a["status"], a["count"] if a["status"] == "reported"
                     else a["replaced"]) for a in response] == case["anchor"][idx]
