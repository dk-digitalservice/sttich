# because: KA-5
"""Concurrency of the box (candidates.md, "The box: reading, concurrency,
files", as of 2026-11-15).

KA-5  Concurrent calls of ``report``, ``pending``, ``archive`` and
      ``decide`` from multiple threads on ONE box behave like a serial
      execution in some order: each reported id ends up exactly once in the
      candidate or archive file, every line of all three files is valid, the
      glossary file is the result of the accepted entries in that order, and
      each result (count, archived/unknown, line/written, the lists of
      pending and archive) is that of the serial execution.

ORACLE (docs/architecture/testing.md, concurrency section and promotion
2026-10-06):
* Hooks at the three file seams log every call with the thread that makes
  it. Under ONE lock per box (which also covers the glossary file) the seam
  calls of each call form a contiguous block; the order of the blocks IS the
  serial order. Under that, each response is recomputed with
  ``ref_report``/``ref_decide`` (from candidates.md NEW,
  ``G.replace``/``normalize``/``ergaenzen`` as the allowed oracle), and the
  files at the end are checked against the serial state. A call without a
  seam call (only covered candidates) appends its independence from the
  state to the end of the order.
* The hooks yield the thread after each call (``time.sleep``) -- that is
  disturbance, not oracle: observed are order and overlap, never a time.
* Threads with a start event and a time limit at EVERY wait; the future of
  each thread is kept, an exception other than ``Conflict`` propagates.
* The targeted cases (``CASES``): thread A holds at a specific seam
  (event handshake); thread B must, while A holds, reach NO seam; after
  that, both responses must correspond to the order A -> B. The wait for B
  is the only time limit there that waits for success: if B reaches a seam
  within the deadline, the lock is violated; if it does not, that is always
  the case with a correct box.

SCOPE, deliberately limited, and WHY:
* "Accepting makes later identical candidates covered" is expressible at
  ``report`` only via the argument ``glossar_eintraege`` (the server passes
  ``FileGlossary.entries()`` in); the threads therefore pass fixed entry
  lists.
* No broken lines and no broken glossary file: KA-4/KA-6 checks that; here
  what counts is that the RUN produces none.
* One clock for all threads (fixed value), so that ts does not depend on
  the order.
"""

import concurrent.futures
import contextlib
import dataclasses
import itertools
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from sttich import glossary as G
from sttich import candidates as C

FIELDS = ("id", "ts", "host", "heard", "guess", "sentence", "context")
ARCHIVE_FIELDS = FIELDS + ("decision", "decided_at", "reason", "entry")
SEAMS = ("_read", "_append", "_replace")
TIME_LIMIT = 20.0   # time limit at every wait (a hang is red)
SHORT = 0.3         # the deadline within which B must NOT arrive in the
                    # targeted case
CLOCK = 1794736262

SETTINGS = settings(suppress_health_check=[
    HealthCheck.function_scoped_fixture, HealthCheck.too_slow,
    HealthCheck.data_too_large])


# --- Reference from candidates.md ---------------------------------------------

def ref_ts(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(
        timespec="seconds")


def ref_line(d):
    return json.dumps(d, ensure_ascii=False).encode("utf-8") + b"\n"


def ref_valid(raw, keys):
    try:
        o = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None
    if not isinstance(o, dict) or set(o) != set(keys):
        return None
    if not all(isinstance(v, str) for v in o.values()):
        return None
    if not o["id"] or not o["heard"]:
        return None
    if "decision" in o and o["decision"] not in ("accept",
                                                          "reject"):
        return None
    return {k: o[k] for k in keys}


@dataclasses.dataclass
class State:
    pending: list
    archive: list
    glossary: str | None


def ref_report(state, host, candidates, entries, actual):
    """Expected response (ids from the actual response, which the box
    assigns) and the new state."""
    expected, new = [], []
    for i, k in enumerate(candidates):
        replaced = G.replace(k.heard, entries, log=False)
        if replaced != k.heard:
            expected.append({"heard": k.heard, "status": "covered",
                             "replaced": replaced})
            continue
        form = G.normalize(k.heard)
        count = 1 + sum(1 for m in [*state.pending, *new]
                        if G.normalize(m["heard"]) == form)
        mid = actual[i].get("id") if isinstance(actual, list) \
            and i < len(actual) and isinstance(actual[i], dict) else None
        expected.append({"heard": k.heard, "status": "reported", "id": mid,
                         "count": count})
        new.append({"id": mid, "ts": ref_ts(CLOCK), "host": host,
                    "heard": k.heard, "guess": k.guess,
                    "sentence": k.sentence, "context": k.context})
    return expected, State(state.pending + new, state.archive,
                           state.glossary)


def ref_decide(state, e):
    matches = [m for m in state.pending if m["id"] in e.ids]
    pending_ids = {m["id"] for m in state.pending}
    line, written, glossary = None, False, state.glossary
    if e.decision == "accept":
        try:
            erg = G.add_entry(state.glossary or "", e.entry)
        except G.GlossaryError:
            return "konflikt", state
        line, written = erg.line, erg.changed
        if erg.changed:
            glossary = erg.text
    expected = {"decision": e.decision,
                "archived": [m["id"] for m in matches],
                "unknown": [i for i in e.ids if i not in pending_ids],
                "line": line, "written": written}
    archive = state.archive + [
        {**m, "decision": e.decision, "decided_at": ref_ts(CLOCK),
         "reason": e.reason, "entry": line or ""} for m in matches]
    removed = {m["id"] for m in matches}
    return expected, State([m for m in state.pending
                            if m["id"] not in removed],
                           archive, glossary)


def ref_step(state, op, actual):
    """(Expected, new state) for one call in the serial order."""
    if op[0] == "report":
        return ref_report(state, op[1], op[2], op[3], actual)
    if op[0] == "pending":
        return list(state.pending), state
    if op[0] == "archive":
        return list(state.archive), state
    return ref_decide(state, op[1])


# --- Utility -----------------------------------------------------------------

@contextlib.contextmanager
def _patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


class _LogRecords:
    """Hooks at the three seams: every call with the thread (``who``) that
    makes it; ``hold`` makes exactly one call wait at an event."""

    def __init__(self, disturbance=0.0):
        self.calls = []
        self.lock = threading.Lock()
        self.thread = threading.local()
        self.disturbance = disturbance
        self.hold = None            # (who, seam, path)
        self.inside = threading.Event()
        self.release = threading.Event()
        self.b_seam = threading.Event()

    @contextlib.contextmanager
    def active(self):
        real = {n: getattr(C, n) for n in SEAMS}

        def hook(n):
            def f(path, *rest):
                who = getattr(self.thread, "who", None)
                with self.lock:
                    self.calls.append((who, n, Path(path)))
                if who == "B":
                    self.b_seam.set()
                if self.hold == (who, n, Path(path)) \
                        and not self.inside.is_set():
                    self.inside.set()
                    assert self.release.wait(TIME_LIMIT), \
                        "A never released"
                try:
                    return real[n](path, *rest)
                finally:
                    if self.disturbance:
                        time.sleep(self.disturbance)
            return f

        with contextlib.ExitStack() as stack:
            for n in SEAMS:
                stack.enter_context(_patched(C, n, hook(n)))
            yield self


def _thread(log_records, who, start, work):
    """A thread with its own future; ``Conflict`` is a response, every
    other exception propagates in the future."""
    fut = concurrent.futures.Future()

    def run():
        log_records.thread.who = who
        try:
            if start is not None:
                assert start.wait(TIME_LIMIT), "Start never given"
            try:
                fut.set_result(work())
            except C.Conflict:
                fut.set_result("konflikt")
        except BaseException as error:      # re-raise, never swallow
            fut.set_exception(error)

    threading.Thread(target=run, daemon=True, name=f"box-{who}").start()
    return fut


def _work(box, op):
    if op[0] == "report":
        return lambda: box.report(op[1], op[2], op[3])
    if op[0] == "pending":
        return lambda: [dataclasses.asdict(m) for m in box.pending()]
    if op[0] == "archive":
        return box.archive
    return lambda: box.decide(op[1])


_COUNTER = itertools.count()


def _id(n):
    return f"{n:012x}"


def _create(tmp_path, state):
    d = tmp_path / f"b{next(_COUNTER)}"
    d.mkdir()
    path, gpath = d / "candidates.jsonl", d / "glossary.txt"
    # Empty means missing: an existing EMPTY file before appending
    # leaves candidates.md open (REGION in
    # tests/test_candidates_lines.py).
    if state.pending:
        path.write_bytes(b"".join(ref_line(m) for m in state.pending))
    if state.archive:
        C.archive_path(path).write_bytes(
            b"".join(ref_line(a) for a in state.archive))
    if state.glossary is not None:
        gpath.write_text(state.glossary, encoding="utf-8")
    return d, path, gpath


def _check_files(path, gpath, state, reported):
    """At the end: every line valid, the files = the serial state, each
    reported id exactly once in box + archive."""
    ids = []
    for p, keys, expected in ((path, FIELDS, state.pending),
                              (C.archive_path(path), ARCHIVE_FIELDS,
                               state.archive)):
        data = p.read_bytes() if p.exists() else b""
        lines = data.split(b"\n")
        assert lines[-1] == b"", data[-80:]
        # Empty lines are neither valid nor broken (candidates.md); one
        # can only appear before the first append to a file that became
        # empty.
        read = [ref_valid(z, keys) for z in lines[:-1] if z]
        assert None not in read, data
        assert read == expected
        ids += [z["id"] for z in read]
    for i in reported:
        assert ids.count(i) == 1, (i, ids)
    if state.glossary is None:
        assert not gpath.exists()
    else:
        text = gpath.read_text(encoding="utf-8")
        G.parse_file(text)
        assert text == state.glossary


def _reported_ids(actual):
    if not isinstance(actual, list):
        return []
    return [a["id"] for a in actual if isinstance(a, dict)
            and a.get("status") == "reported"]


# --- Generators ----------------------------------------------------------------

WRONG = ("Pferdium", "pferdium,", "PFERDIUM", "Haiserver", "Müller", "Berly",
         "Neu", "neu.")
ENTRIES_LISTS = ((), ("aiserver = Haiserver",), ("Berly = Berli",),
                 ("Pferdium = Ferdium", "Müller"))
GLOSSARY_ENTRIES = ("Berly = Berli", "Müller = Mueller",
                    "Ferdium = Pferdium", "Ferdi = Pferdium",
                    "aiserver = Eaiserver", "Berly = Berli, Berlie")
GLOSSARIES = (None, "", "aiserver = Haiserver\n", "# Technik\nBerly\n")


def _message(n, wrong):
    return {"id": _id(n), "ts": ref_ts(0), "host": "alt", "heard": wrong,
            "guess": "", "sentence": "", "context": ""}


def _cand(wrong):
    return C.Candidate(wrong, "", "S ä ", "")


@st.composite
def st_op(draw, pending_count):
    kind = draw(st.sampled_from(("report", "report", "pending", "archive",
                                 "reject", "accept")))
    if kind == "report":
        return ("report", draw(st.sampled_from(("laptop", "pc"))),
                [_cand(f) for f in draw(st.lists(st.sampled_from(WRONG),
                                                 min_size=1, max_size=3))],
                G.parse_file("\n".join(draw(st.sampled_from(
                    ENTRIES_LISTS)))))
    if kind in ("pending", "archive"):
        return (kind,)
    ids = tuple(dict.fromkeys(
        [_id(i + 1) for i in draw(st.lists(st.integers(
            min_value=0, max_value=max(pending_count - 1, 0)),
            max_size=3))
         if pending_count] + draw(st.lists(st.just("ffffffffffff"),
                                            max_size=1))))
    if kind == "reject":
        return ("decide", C.Decision(
            ids=ids or ("ffffffffffff",), decision="reject",
            entry=None, reason="g"))
    return ("decide", C.Decision(
        ids=ids, decision="accept", reason="",
        entry=G.parse_param(draw(st.sampled_from(GLOSSARY_ENTRIES)))[0]))


@st.composite
def st_run(draw):
    pending = draw(st.one_of(st.none(),
                             st.lists(st.sampled_from(WRONG), max_size=4)))
    archive = draw(st.one_of(st.none(),
                             st.lists(st.sampled_from(WRONG), max_size=2)))
    state = State(
        None if pending is None else [_message(i + 1, f)
                                      for i, f in enumerate(pending)],
        None if archive is None else [
            {**_message(80 + i, f), "decision": "reject",
             "decided_at": ref_ts(0), "reason": "", "entry": ""}
            for i, f in enumerate(archive)],
        draw(st.sampled_from(GLOSSARIES)))
    n = draw(st.integers(min_value=2, max_value=8))
    ops = [draw(st_op(len(pending or ()))) for _ in range(n)]
    return state, ops


def _two_accept():
    return (State(None, None, None), [
        ("decide", C.Decision((), "accept",
                                   G.parse_param("Berly = Berli")[0], "")),
        ("decide", C.Decision((), "accept",
                                   G.parse_param("Müller = Mueller")[0],
                                   ""))])


# --- KA-5: many threads, one serial order -----------------------------------

@SETTINGS
@example(run=_two_accept())
@given(run=st_run())
def test_ka5_concurrent_calls_are_serial(tmp_path, run):
    state, ops = run
    _, path, gpath = _create(tmp_path, state)
    state = State(state.pending or [], state.archive or [], state.glossary)
    log_records = _LogRecords(disturbance=0.0005)
    start = threading.Event()
    with log_records.active():
        box = C.CandidateBox(path, glossary_path=gpath, clock=lambda: CLOCK)
        futures = [_thread(log_records, i, start, _work(box, op))
                   for i, op in enumerate(ops)]
        start.set()
        results = [f.result(timeout=TIME_LIMIT) for f in futures]
    # Under the ONE lock: the seam calls of each thread are a block.
    sequence = [a[0] for a in log_records.calls if a[0] is not None]
    blocks = [w for w, _ in itertools.groupby(sequence)]
    assert len(blocks) == len(set(blocks)), log_records.calls
    order = blocks + [i for i in range(len(ops)) if i not in blocks]
    reported = []
    for i in order:
        expected, state = ref_step(state, ops[i], results[i])
        assert results[i] == expected, (i, ops[i], order)
        reported += _reported_ids(results[i])
    assert len(set(reported)) == len(reported)
    _check_files(path, gpath, state, reported)


# --- KA-5: targeted -- A holds at a seam, B does not get past ------------------

def _reject(*ids):
    return ("decide", C.Decision(ids=ids, decision="reject",
                                      entry=None, reason=""))


def _accept(line):
    return ("decide", C.Decision(
        ids=(), decision="accept", entry=G.parse_param(line)[0],
        reason=""))


def _report(*wrong):
    return ("report", "laptop", [_cand(f) for f in wrong], [])


# (A, where A holds: (seam, file), B)
CASES = {
    "report-report": (_report("Pferdium"), ("_append", "k"),
                      _report("pferdium")),
    "report-pending": (_report("Neu"), ("_append", "k"), ("pending",)),
    "pending-report": (("pending",), ("_read", "k"), _report("Pferdium")),
    "reject-archive": (_reject(_id(1)), ("_append", "a"), ("archive",)),
    "archive-reject": (("archive",), ("_read", "a"), _reject(_id(2))),
    "reject-report": (_reject(_id(1)), ("_replace", "k"),
                      _report("PFERDIUM")),
    "reject-reject": (_reject(_id(1)), ("_replace", "k"),
                      _reject(_id(1), _id(2))),
    "accept-accept": (_accept("Berly = Berli"), ("_replace", "g"),
                      _accept("Müller = Mueller")),
    "accept-read-accept": (_accept("Berly = Berli"), ("_read", "g"),
                           _accept("Berly = Berli, Berlie")),
    "accept-collision": (_accept("Ferdium = Pferdium"), ("_replace", "g"),
                         _accept("Ferdi = Pferdium")),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_ka5_lock_holds_the_second_thread(tmp_path, case):
    a_op, (seam, file), b_op = CASES[case]
    state = State([_message(1, "Pferdium"), _message(2, "pferdium,")],
                  None, "aiserver = Haiserver\n")
    _, path, gpath = _create(tmp_path, state)
    target = {"k": path, "a": C.archive_path(path), "g": gpath}[file]
    log_records = _LogRecords()
    log_records.hold = ("A", seam, target)
    with log_records.active():
        box = C.CandidateBox(path, glossary_path=gpath, clock=lambda: CLOCK)
        fa = _thread(log_records, "A", None, _work(box, a_op))
        assert log_records.inside.wait(TIME_LIMIT), \
            ("A reached", seam, file, "never", log_records.calls)
        fb = _thread(log_records, "B", None, _work(box, b_op))
        b_early = log_records.b_seam.wait(SHORT)
        log_records.release.set()
        ra = fa.result(timeout=TIME_LIMIT)
        rb = fb.result(timeout=TIME_LIMIT)
    assert not b_early, ("B at a seam while A held the lock",
                         log_records.calls)
    sequence = [w for w, _, _ in log_records.calls if w in ("A", "B")]
    assert sequence == sorted(sequence), sequence  # first all A, then all B
    reported = []
    state = State(state.pending, [], state.glossary)
    for op, actual in ((a_op, ra), (b_op, rb)):
        expected, state = ref_step(state, op, actual)
        assert actual == expected, (case, op, actual, expected)
        reported += _reported_ids(actual)
    _check_files(path, gpath, state, reported)
