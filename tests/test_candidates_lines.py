# why: KA-1, KA-6
"""Lines of the candidates and archive file (candidates.md,
section "Message and Line", as of 2026-11-15).

KA-1  Every written candidate line is EXACTLY ONE line (UTF-8, no
      U+000A inside, exactly one ``\\n`` at the end) with the seven keys
      in the order FIELDS; ``pending()`` returns the same messages field
      by field (roundtrip). Same for the archive line with the eleven
      keys and ``archive()``.
KA-6  Read at ``b"\\n"``, decode and check each line; ``pending()`` and
      ``archive()`` return exactly the valid lines; missing file is empty
      without warning; EXACTLY ONE WARNING per change in the number of
      broken lines per file; the builder reads only the candidates file,
      at most once; before appending to a file without ``\\n`` at the end,
      first write a ``\\n``; no broken line disappears.

ORACLE: ``ref_line``, ``ref_valid`` and ``ref_read`` are written fresh
from candidates.md (``json.dumps(dict, ensure_ascii=False).encode() +
b"\\n"``; split at ``b"\\n"``, validity per "Message and Line" and "The
archive line"). From ``sttich.candidates`` only the dataclasses come as
containers for input and the unit under test, never an oracle.
The clock is fixed (``clock=``), the ids are read from the response.

SCOPE, deliberately limited, and WHY:
* No text with surrogates: they are not encodable as UTF-8, and
  candidates.md says nothing about them.
* Candidates to ``report`` are stripped and within limits: ``report``
  gets CHECKED candidates; the stripping checks KA-3.
* A file does not disappear after the first read: whether "broken
  lines -> file missing" is a warning is left open by candidates.md
  ("missing file without warning" vs "per change in the number").
* No EXISTING but empty file (0 bytes) before the ``\\n`` repair: "the
  last byte" does not exist there.
* Empty lines only from ASCII whitespace (`` ``, ``\\t``, ``\\r``); valid
  lines carry their keys in the order FIELDS (resp. FIELDS +
  DECISION_FIELDS), because only so does the module write them.
"""

import contextlib
import dataclasses
import itertools
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from sttich import glossary as G
from sttich import candidates as C

FIELDS = ("id", "ts", "host", "heard", "guess", "sentence", "context")
DECISION_FIELDS = ("decision", "decided_at", "reason", "entry")
ARCHIVE_FIELDS = FIELDS + DECISION_FIELDS
LIMITS = {"host": 64, "heard": 200, "guess": 200, "sentence": 1000,
          "context": 2000, "reason": 1000}
LOG_CANDIDATES = "sttich.candidates"
LOG_GLOSSARY = "sttich.glossary"
SEAMS = ("_read", "_append", "_replace")
TS_EXAMPLE = (1794736262, "2026-11-15T09:51:02+00:00")

RELAXED = settings(suppress_health_check=[
    HealthCheck.function_scoped_fixture, HealthCheck.too_slow,
    HealthCheck.data_too_large])


# --- Reference from candidates.md ---------------------------------------------

def ref_ts(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(
        timespec="seconds")


def ref_line(d):
    """One line: ``json.dumps(dict, ensure_ascii=False)`` + exactly one ``\\n``."""
    return json.dumps(d, ensure_ascii=False).encode("utf-8") + b"\n"


def ref_valid(raw, keys):
    """``"empty"``, ``"broken"`` or the dict of the line (candidates.md)."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "broken"
    if not text.strip():
        return "empty"
    try:
        o = json.loads(text)
    except ValueError:
        return "broken"
    if not isinstance(o, dict) or set(o) != set(keys):
        return "broken"
    if not all(isinstance(v, str) for v in o.values()):
        return "broken"
    if not o["id"] or not o["heard"]:
        return "broken"
    if "decision" in keys and o["decision"] not in (
            "accept", "reject"):
        return "broken"
    return {k: o[k] for k in keys}


def ref_read(data, keys):
    """Split ONLY at ``b"\\n"``; (valid dicts in file order, number of
    broken lines). ``None`` means: the file is missing."""
    if data is None:
        return [], 0
    good, broken = [], 0
    for raw in data.split(b"\n"):
        z = ref_valid(raw, keys)
        if z == "broken":
            broken += 1
        elif z != "empty":
            good.append(z)
    return good, broken


# --- Helpers -----------------------------------------------------------------

class _Collector(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.NOTSET)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@contextlib.contextmanager
def _log_records():
    """Log handler on BOTH loggers; yields {name: [records]}."""
    old, records = {}, {}
    for name in (LOG_CANDIDATES, LOG_GLOSSARY):
        log = logging.getLogger(name)
        h = _Collector()
        old[name] = (log, h, log.level, log.propagate)
        log.addHandler(h)
        log.setLevel(logging.DEBUG)
        log.propagate = False
        records[name] = h.records
    try:
        yield records
    finally:
        for log, h, level, propagate in old.values():
            log.removeHandler(h)
            log.setLevel(level)
            log.propagate = propagate


def _warnings(records):
    n = sum(1 for r in records[LOG_CANDIDATES]
            if r.levelno == logging.WARNING)
    records[LOG_CANDIDATES].clear()
    return n


@contextlib.contextmanager
def _patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


class _Seams:
    """Hooks on the three file seams (resolved at runtime via the
    module): each call is logged with name, path and data, then the
    real seam runs."""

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

    def count(self, name, path=None):
        return sum(1 for a in self.calls
                   if a[0] == name and (path is None or a[1] == Path(path)))


_NR = itertools.count()


def _folder(tmp_path):
    d = tmp_path / f"b{next(_NR)}"
    d.mkdir()
    return d


def _clock(values):
    """A fixed clock; ``values`` is a list with ONE value that the test
    sets before each call."""
    return lambda: values[0]


# --- Generators ----------------------------------------------------------------

# The characters at which a line can break (candidates.md, measured
# 2026-11-13/15), plus umlauts, emoji and whitespace INSIDE.
SPECIAL = "\n\r \x85\x1c\x00\"\\äöüßÄ😀 \t-.,!"
CHARS = st.one_of(st.sampled_from(SPECIAL), st.characters(codec="utf-8"))
EDGES = "aZäß😀\"\\x"
LETTERS = "aZäßxÖ"


def _exact(n, rand=EDGES):
    """A stripped text with EXACTLY ``n`` code points (cheap: repetition
    of a short piece, the edges without whitespace)."""
    def build(piece, e):
        if n == 1:
            return e
        return e + (piece * n)[:n - 2] + e
    return st.builds(build, st.text(CHARS, min_size=1, max_size=6),
                     st.sampled_from(rand))


def _free(limit, rand=EDGES, empty=True):
    """Stripped text up to ``limit`` code points, often exactly at the limit."""
    short = st.builds(lambda a, m, b: (a + m + b)[:limit],
                     st.sampled_from(rand), st.text(CHARS, max_size=30),
                     st.sampled_from(rand))
    parts = [short, _exact(limit, rand), _exact(1, rand)]
    if empty:
        parts.append(st.just(""))
    return st.one_of(*parts)


st_host = _free(LIMITS["host"], empty=False)
st_heard = _free(LIMITS["heard"], rand=LETTERS, empty=False)


@st.composite
def st_candidate(draw):
    return C.Candidate(
        heard=draw(st_heard),
        guess=draw(_free(LIMITS["guess"])),
        sentence=draw(_free(LIMITS["sentence"])),
        context=draw(_free(LIMITS["context"])),
    )


st_time = st.one_of(st.just(TS_EXAMPLE[0]),
                    st.integers(min_value=0, max_value=4_102_444_800),
                    st.floats(min_value=0, max_value=4e9, allow_nan=False))

st_requests = st.lists(
    st.tuples(st_host, st.lists(st_candidate(), min_size=1, max_size=5),
              st_time),
    min_size=1, max_size=4)


def _check_file(data, keys):
    """State predicate KA-1: number of ``\\n`` = number of lines, each line
    valid UTF-8 and ``json.loads``-able with exactly the keys in
    order, all values strings."""
    assert data.endswith(b"\n"), data[-80:]
    pieces = data.split(b"\n")
    assert pieces[-1] == b""
    for raw in pieces[:-1]:
        o = json.loads(raw.decode("utf-8"))
        assert list(o) == list(keys), o
        assert all(isinstance(v, str) for v in o.values()), o
    return len(pieces) - 1


# --- KA-1: Candidate line and roundtrip --------------------------------------

EXAMPLE_REQUESTS = [
    # candidates.md, measured 2026-11-13/15: U+0085 stays raw and is ONE
    # line; \n, \r and \x1c are neutralized.
    ("laptop", [C.Candidate("a d\x85e", "Ferdium", "x y\x85z\nq\x1c",
                           "ctx\r\nzwei \"q\" \\ ä 😀")], TS_EXAMPLE[0]),
    ("pc", [C.Candidate("Pferdium", "", "", ""),
            C.Candidate("pferdium,", "", "", "")], TS_EXAMPLE[0] + 60),
]


@RELAXED
@example(requests=EXAMPLE_REQUESTS)
@given(requests=st_requests)
def test_ka1_candidate_line_and_roundtrip(tmp_path, requests):
    """Every sequence of requests via ``report``: the file is exactly the
    concatenation of ``ref_line`` per reported candidate (byte for byte),
    each line individually valid, and ``pending()`` returns every message
    field by field in the same order."""
    d = _folder(tmp_path)
    path = d / "candidates.jsonl"
    time = [0]
    box = C.CandidateBox(path, clock=_clock(time))
    expected_bytes = b""
    expected = []
    for host, candidates, seconds in requests:
        time[0] = seconds
        response = box.report(host, candidates, [])
        assert [a["status"] for a in response] == ["reported"] * len(candidates)
        for k, a in zip(candidates, response):
            m = {"id": a["id"], "ts": ref_ts(seconds), "host": host,
                 "heard": k.heard, "guess": k.guess,
                 "sentence": k.sentence, "context": k.context}
            expected.append(m)
            expected_bytes += ref_line(m)
            if seconds == TS_EXAMPLE[0]:
                assert m["ts"] == TS_EXAMPLE[1]
        data = path.read_bytes()
        assert data == expected_bytes
        assert _check_file(data, FIELDS) == len(expected)
        pending = box.pending()
        assert all(type(m) is C.Report for m in pending)
        assert [dataclasses.asdict(m) for m in pending] == expected
        assert [list(dataclasses.asdict(m)) for m in pending] == \
            [list(FIELDS)] * len(expected)
    # A fresh box on the same file reads the same (the file IS the state).
    assert [dataclasses.asdict(m)
            for m in C.CandidateBox(path, clock=_clock(time)).pending()] == expected
    # The example from candidates.md: U+0085 and U+2028 keep the line whole.
    if requests is EXAMPLE_REQUESTS:
        assert expected_bytes.count(b"\n") == 3
        assert len(expected_bytes.decode("utf-8").splitlines()) > 3


# --- KA-1: Archive line and roundtrip -------------------------------------------

st_reason = st.one_of(st.just(""), _free(LIMITS["reason"]))


@st.composite
def st_decisions(draw, count):
    """A sequence of decisions over indices 0..count-1: each
    message at most once, reject and accept, with and without reason."""
    seq = draw(st.permutations(range(count)))
    out = []
    while seq:
        n = draw(st.integers(min_value=1, max_value=len(seq)))
        part, seq = seq[:n], seq[n:]
        kind = draw(st.sampled_from(("reject", "accept")))
        out.append((part, kind, draw(st_reason), draw(st_time)))
        if draw(st.booleans()):
            break
    return out


@RELAXED
@given(st.data())
def test_ka1_archive_line_and_roundtrip(tmp_path, data):
    """Report, then decide: the archive file is exactly the concatenation
    of ``ref_line`` over the eleven keys (the seven of the message with
    equal values, then decision, decided_at from the clock, reason, entry),
    and ``archive()`` returns each line as a dict in this key order."""
    requests = data.draw(st_requests, label="requests")
    d = _folder(tmp_path)
    path = d / "candidates.jsonl"
    gpath = d / "glossary.txt"
    time = [0]
    box = C.CandidateBox(path, glossary_path=gpath, clock=_clock(time))
    messages = []
    for host, candidates, seconds in requests:
        time[0] = seconds
        for k, a in zip(candidates, box.report(host, candidates, [])):
            messages.append({"id": a["id"], "ts": ref_ts(seconds),
                             "host": host, "heard": k.heard,
                             "guess": k.guess, "sentence": k.sentence,
                             "context": k.context})
    decisions = data.draw(st_decisions(len(messages)),
                          label="decisions")
    archive_bytes = b""
    archive = []
    decided = set()
    for nr, (part, kind, reason, seconds) in enumerate(decisions):
        time[0] = seconds
        ids = tuple(messages[i]["id"] for i in part)
        entry = (G.parse_param(f"Zqneu{nr} = Zqvar{nr}")[0]
                 if kind == "accept" else None)
        r = box.decide(C.Decision(
            ids=ids, decision=kind, entry=entry, reason=reason))
        line = r["line"] if kind == "accept" else ""
        assert isinstance(line, str)
        for i in sorted(part):               # file order
            a = {**messages[i], "decision": kind,
                 "decided_at": ref_ts(seconds), "reason": reason,
                 "entry": line}
            archive.append(a)
            archive_bytes += ref_line(a)
            decided.add(i)
        data = C.archive_path(path).read_bytes()
        assert data == archive_bytes
        assert _check_file(data, ARCHIVE_FIELDS) == len(archive)
        delivered = box.archive()
        assert delivered == archive
        assert [list(x) for x in delivered] == [list(ARCHIVE_FIELDS)] * len(archive)
        assert [dataclasses.asdict(m) for m in box.pending()] == \
            [m for i, m in enumerate(messages) if i not in decided]


# --- KA-6: Reading, broken lines, warnings ------------------------------------

@st.composite
def st_valid(draw, keys):
    d = {k: draw(_free(40)) for k in keys}
    d["id"] = draw(st.text("0123456789abcdef", min_size=12, max_size=12))
    d["heard"] = draw(st_heard)
    if "decision" in keys:
        d["decision"] = draw(st.sampled_from(("accept", "reject")))
    # Empty required values other than id/heard are VALID (candidates.md
    # names only id and heard as "not empty").
    if draw(st.booleans()):
        d[draw(st.sampled_from(("host", "ts", "sentence")))] = ""
    ascii_ = draw(st.booleans())
    return json.dumps(d, ensure_ascii=ascii_).encode("utf-8")


@st.composite
def st_broken(draw, keys):
    raw = draw(st_valid(keys))
    d = json.loads(raw)
    kind = draw(st.sampled_from((
        "utf8", "utf8_end", "half", "no_json", "no_object", "missing",
        "extra", "id_empty", "heard_empty", "not_string", "decision")))
    if kind == "utf8":
        return b"\xff" + raw
    if kind == "utf8_end":
        return raw[:-1] + b"\xc3" + raw[-1:]
    if kind == "half":
        return raw[:draw(st.integers(min_value=1, max_value=len(raw) - 1))]
    if kind == "no_json":
        return draw(st.sampled_from((b"nicht json", b"{\"halb", b"{,}")))
    if kind == "no_object":
        return draw(st.sampled_from((
            b"[1]", b"\"s\"", b"5", b"null", b"true",
            json.dumps(list(d.values()), ensure_ascii=False).encode())))
    if kind == "missing":
        del d[draw(st.sampled_from(keys))]
    elif kind == "extra":
        d[draw(st.sampled_from(("x", "ID", "count")))] = "1"
    elif kind == "id_empty":
        d["id"] = ""
    elif kind == "heard_empty":
        d["heard"] = ""
    elif kind == "not_string":
        d[draw(st.sampled_from(keys))] = draw(
            st.sampled_from((5, None, ["k"], {"a": "b"}, True, 1.5)))
    elif "decision" in keys:
        d["decision"] = draw(st.sampled_from(
            ("Accept", "", "reject ", "pending")))
    else:
        d["heard"] = ""
    return json.dumps(d, ensure_ascii=False).encode("utf-8")


def st_content(keys, empty_allowed=True):
    """A file content as bytes: valid, broken and empty lines in
    arbitrary order, with or without ``\\n`` at the end."""
    line = st.one_of(st_valid(keys), st_broken(keys),
                     st.sampled_from((b"", b" ", b"\t", b"\r", b"  \r")))
    return st.builds(
        lambda lines, end: b"\n".join(lines) + (b"\n" if end else b""),
        st.lists(line, min_size=0 if empty_allowed else 1, max_size=8),
        st.booleans())


st_file = st.one_of(st.none(), st_content(FIELDS))
st_archive = st.one_of(st.none(), st_content(ARCHIVE_FIELDS))


def _write(path, data):
    if data is not None:
        path.write_bytes(data)


HALF_LINE = (
    b'{"id": "0123456789ab", "ts": "2026-11-15T09:51:02+00:00", "host": "h", '
    b'"heard": "Pferdium", "guess": "", "sentence": "a\xe2\x80\xa8b\xc2\x85c", '
    b'"context": ""}\n{"halb')


ARCHIVE_LINE = json.dumps({
    "id": "0123456789ac", "ts": TS_EXAMPLE[1], "host": "h", "heard": "Ferdi",
    "guess": "", "sentence": "", "context": "", "decision": "reject",
    "decided_at": TS_EXAMPLE[1], "reason": "", "entry": ""}).encode() + b"\n"


@RELAXED
# The counters are PER FILE: a broken line in the box does not make the
# clean archive a "change", and vice versa.
@example(start=(HALF_LINE, ARCHIVE_LINE),
         steps=[("archive", None), ("pending", None),
                ("a", ARCHIVE_LINE + b"[1]\n"), ("archive", None),
                ("pending", None), ("k", b""), ("pending", None),
                ("archive", None)])
@example(start=(HALF_LINE, None),
         steps=[("pending", None), ("pending", None), ("archive", None),
                ("k", HALF_LINE + b"\n{\"x"), ("pending", None),
                ("k", HALF_LINE), ("pending", None),
                ("k", b"\n"), ("pending", None)])
@given(start=st.tuples(st_file, st_archive),
       steps=st.lists(st.one_of(
           st.tuples(st.sampled_from(("pending", "archive")), st.none()),
           st.tuples(st.just("k"), st_content(FIELDS)),
           st.tuples(st.just("a"), st_content(ARCHIVE_FIELDS))), max_size=8))
def test_ka6_read_and_warning_per_change(tmp_path, start, steps):
    """Every content of both files and every sequence of reads and writes
    from outside: ``pending()``/``archive()`` return exactly ``ref_read``;
    the builder reads the candidates file at most once, archive and glossary
    not at all; EXACTLY ONE WARNING per change in the number of broken lines
    per file, also at build time (if > 0), never per call; reading writes
    nothing."""
    d = _folder(tmp_path)
    path = d / "candidates.jsonl"
    apath = C.archive_path(path)
    gpath = d / "glossary.txt"
    gpath.write_bytes(b"aiserver = Haiserver\n")
    _write(path, start[0])
    _write(apath, start[1])
    seams = _Seams()
    with seams.active(), _log_records() as records:
        box = C.CandidateBox(path, glossary_path=gpath)
        assert seams.count("_read", path) <= 1
        assert seams.count("_read", apath) == 0
        assert seams.count("_read", gpath) == 0
        last = {"k": ref_read(start[0], FIELDS)[1], "a": 0}
        assert _warnings(records) == (1 if last["k"] > 0 else 0)
        content = {"k": start[0], "a": start[1]}
        for kind, new in steps:
            if kind in ("k", "a"):
                (path if kind == "k" else apath).write_bytes(new)
                content[kind] = new
                continue
            file_, keys = (("k", FIELDS) if kind == "pending"
                           else ("a", ARCHIVE_FIELDS))
            good, broken = ref_read(content[file_], keys)
            if kind == "pending":
                delivered = [dataclasses.asdict(m) for m in box.pending()]
            else:
                delivered = box.archive()
            assert delivered == good
            assert _warnings(records) == (1 if broken != last[file_] else 0), \
                (kind, broken, last)
            last[file_] = broken
        assert seams.count("_append") == 0 and seams.count("_replace") == 0
        assert seams.count("_read", gpath) == 0
        assert records[LOG_GLOSSARY] == []
    # Reading does not touch any file; a missing one stays missing.
    for p, file_content in ((path, content["k"]), (apath, content["a"])):
        if file_content is None:
            assert not p.exists()
        else:
            assert p.read_bytes() == file_content


def test_ka6_missing_files_are_empty_without_warning(tmp_path):
    """If both files and their directory are missing, the box is empty: no
    error, no warning, nothing created."""
    path = tmp_path / "nosuchdir" / "candidates.jsonl"
    with _log_records() as records:
        box = C.CandidateBox(path)
        assert box.pending() == [] and box.archive() == []
        assert box.pending() == [] and box.archive() == []
        assert records[LOG_CANDIDATES] == [] and records[LOG_GLOSSARY] == []
    assert not (tmp_path / "nosuchdir").exists()


# --- KA-6: \\n repair and broken lines stay in place -----------------------

@RELAXED
@example(old=HALF_LINE, old_archive=b"{\"halb", candidates=[
    C.Candidate("Neu", "", "", "")], time_=TS_EXAMPLE[0])
@given(old=st.one_of(st.none(), st_content(FIELDS, empty_allowed=False)),
       old_archive=st.one_of(st.none(), st_content(ARCHIVE_FIELDS,
                                                   empty_allowed=False)),
       candidates=st.lists(st_candidate(), min_size=1, max_size=3),
       time_=st_time)
def test_ka6_repair_before_appending(tmp_path, old, old_archive,
                                     candidates, time_):
    """``report`` to a candidates file and ``decide`` to an archive file
    whose last byte is not ``\\n`` write a ``\\n`` FIRST; the old bytes stay
    as they are otherwise, every broken line included, and every old and new
    line is complete afterwards."""
    if old == b"" or old_archive == b"":
        return                  # SCOPE: existing empty file, see above
    d = _folder(tmp_path)
    path = d / "candidates.jsonl"
    apath = C.archive_path(path)
    _write(path, old)
    _write(apath, old_archive)
    box = C.CandidateBox(path, clock=lambda: time_)
    host = "laptop"
    response = box.report(host, candidates, [])
    new = [{"id": a["id"], "ts": ref_ts(time_), "host": host,
            "heard": k.heard, "guess": k.guess, "sentence": k.sentence,
            "context": k.context} for k, a in zip(candidates, response)]
    before = old or b""
    repair = b"\n" if before and not before.endswith(b"\n") else b""
    expected = before + repair + b"".join(ref_line(m) for m in new)
    assert path.read_bytes() == expected
    old_good = ref_read(old, FIELDS)[0]
    assert [dataclasses.asdict(m) for m in box.pending()] == old_good + new
    # Every broken line of the old file is still there (count unchanged).
    assert ref_read(expected, FIELDS)[1] == ref_read(old, FIELDS)[1]

    # Archive: reject a message; the archive file gets the repair.
    r = box.decide(C.Decision(
        ids=(new[0]["id"],), decision="reject", entry=None,
        reason=""))
    assert r["archived"] == [new[0]["id"]]
    a_before = old_archive or b""
    a_repair = b"\n" if a_before and not a_before.endswith(b"\n") else b""
    line = {**new[0], "decision": "reject", "decided_at": ref_ts(time_),
            "reason": "", "entry": ""}
    a_expected = a_before + a_repair + ref_line(line)
    assert apath.read_bytes() == a_expected
    assert box.archive() == ref_read(old_archive, ARCHIVE_FIELDS)[0] + [line]
    assert ref_read(a_expected, ARCHIVE_FIELDS)[1] == \
        ref_read(old_archive, ARCHIVE_FIELDS)[1]
    # The candidates file without the rejected line: the old bytes are still
    # further up, byte for byte.
    assert path.read_bytes() == before + repair + b"".join(
        ref_line(m) for m in new[1:])
