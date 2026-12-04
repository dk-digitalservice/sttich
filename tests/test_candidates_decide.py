# why: KA-4, contract candidates._read, contract candidates._append, contract candidates._replace
"""Seam over ``Box.decide`` and the three file seams
(candidates.md, "Deciding: accept into the glossary, reject into the archive" and
"The box: reading, concurrency, files").

KA-4  For every box state (valid, corrupt, empty lines, also without a
      trailing ``\\n``, also missing), every glossary file state (no path,
      missing, empty, valid, already containing the entry, collision,
      corrupt, not UTF-8) and every checked decision: conflict with no file
      change at all, where required; otherwise glossary =
      ``G.add_entry(old, entry).text`` (only when ``changed``), candidates
      file = the old lines minus the decided ones, byte for byte; archive
      extended by one line per match; return value exactly
      {decision, archived, unknown, line, written}; order glossary
      _replace -> archive _append -> box _replace, and if a seam raises, the
      files of the FOLLOWING steps are untouched.
Contract of the three seams: ``_read`` returns the bytes and lets
      ``FileNotFoundError`` pass through; ``_append`` appends;
      ``_replace`` replaces via a temp file (a hard link to the old file
      keeps the old content), takes over the permission bits of the old
      file or sets 0o644 and leaves no temp file behind; the three are the
      ONLY file accesses (axis ``speicher``: the seams serve a dictionary,
      the directory does not exist at all).

ORACLE: line filter, ``ref_archive_line`` and ``ref_decide`` from
candidates.md, NEW; ``G.add_entry`` is an allowed oracle (candidates.md,
invariants). The hooks log EVERY argument (name, path, data).

REGION, deliberately limited, and WHY:
* If the candidates file ends WITHOUT ``\\n``, its last line is never
  matched (always a half line): whether the ``\\n`` of the second-to-last
  line remains when the last, undermined line is removed is left open by
  candidates.md.
* No existing but empty archive file (0 bytes): "the last byte" does not
  exist there (as in tests/test_kandidaten_zeilen.py).
* Valid messages have pairwise distinct ids (only so does the module
  write them).
"""

import contextlib
import itertools
import json
import logging
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from sttich import glossary as G
from sttich import candidates as C

FIELDS = ("id", "ts", "host", "heard", "guess", "sentence", "context")
ARCHIVE_FIELDS = FIELDS + ("decision", "decided_at", "reason", "entry")
LOG_CANDIDATES = "sttich.candidates"
LOG_GLOSSARY = "sttich.glossary"
SEAMS = ("_read", "_append", "_replace")

STRICT = settings(suppress_health_check=[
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
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not text.strip():
        return None
    try:
        o = json.loads(text)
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


def ref_read(data, keys):
    if data is None:
        return []
    return [z for z in (ref_valid(r, keys) for r in data.split(b"\n"))
            if z is not None]


def ref_archive_line(message, e, decided, line):
    return ref_line({**message, "decision": e.decision,
                     "decided_at": decided, "reason": e.reason,
                     "entry": line or ""})


def ref_decide(k, a, g, has_gpath, e, decided):
    """``("konflikt",)`` or ``("ok", return_value, steps)``; ``steps``
    are (seam, file "g"/"a"/"k", data) in the prescribed order."""
    segments = [] if k is None else k.split(b"\n")
    valid = [(i, m) for i, m in enumerate(
        ref_valid(s, FIELDS) for s in segments) if m is not None]
    matches = [(i, m) for i, m in valid if m["id"] in e.ids]
    open_ids = {m["id"] for _, m in valid}
    line, written, steps = None, False, []
    if e.decision == "accept":
        if not has_gpath:
            return ("konflikt",)
        try:
            text = "" if g is None else g.decode("utf-8")
            erg = G.add_entry(text, e.entry)
        except (UnicodeDecodeError, G.GlossaryError):
            return ("konflikt",)
        line, written = erg.line, erg.changed
        if erg.changed:
            steps.append(("_replace", "g", erg.text.encode("utf-8")))
    if matches:
        fixup = b"\n" if a and not a.endswith(b"\n") else b""
        steps.append(("_append", "a", fixup + b"".join(
            ref_archive_line(m, e, decided, line) for _, m in matches)))
        gone = {i for i, _ in matches}
        steps.append(("_replace", "k", b"\n".join(
            s for i, s in enumerate(segments) if i not in gone)))
    return_value = {"decision": e.decision,
                    "archived": [m["id"] for _, m in matches],
                    "unknown": [i for i in e.ids if i not in open_ids],
                    "line": line, "written": written}
    return ("ok", return_value, steps)


# --- Tooling -----------------------------------------------------------------

class _Collector(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.NOTSET)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@contextlib.contextmanager
def _log_records():
    old, bundle = {}, {}
    for name in (LOG_CANDIDATES, LOG_GLOSSARY):
        log = logging.getLogger(name)
        h = _Collector()
        old[name] = (log, h, log.level, log.propagate)
        log.addHandler(h)
        log.setLevel(logging.DEBUG)
        log.propagate = False
        bundle[name] = h.records
    try:
        yield bundle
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


class _World:
    """The three files, either on disk under tmp_path (the hooks call the
    real seams) or in a dictionary (the hooks ARE the files; the directory
    does not exist -- any file access around the hooks fails). Every seam
    call is logged with all its arguments; ``raises`` plants an OSError in
    exactly one step (the hook raises BEFORE it touches the file)."""

    def __init__(self, d, memory):
        self.d = d
        self.memory = {} if memory else None
        self.calls = []
        self.raises = None

    def place(self, path, data, mode):
        if data is None:
            return
        if self.memory is not None:
            self.memory[Path(path)] = data
        else:
            Path(path).write_bytes(data)
            os.chmod(path, mode)

    def read(self, path):
        if self.memory is not None:
            return self.memory.get(Path(path))
        return Path(path).read_bytes() if Path(path).exists() else None

    @contextlib.contextmanager
    def active(self):
        real = {n: getattr(C, n) for n in SEAMS}

        def hook(n):
            def f(path, *rest):
                p = Path(path)
                self.calls.append((n, p, *rest))
                if self.raises is not None and self.raises == (n, p):
                    raise OSError(f"Hook: {n} {p}")
                if self.memory is None:
                    return real[n](path, *rest)
                if n == "_read":
                    if p not in self.memory:
                        raise FileNotFoundError(str(p))
                    return self.memory[p]
                if n == "_append":
                    self.memory[p] = self.memory.get(p, b"") + rest[0]
                else:
                    self.memory[p] = rest[0]
                return None
            return f

        with contextlib.ExitStack() as stack:
            for n in SEAMS:
                stack.enter_context(_patched(C, n, hook(n)))
            yield self

    def invokes(self):
        return [a for a in self.calls if a[0] != "_read"]


_NR = itertools.count()


def _id(n):
    return f"{n:012x}"


# --- Generators ----------------------------------------------------------------

WRONG = ("Pferdium", "pferdium,", "Haiserver", "Müller", "Berly", "a d\x85e")
CORRUPT = (b"{\"halb", b"\xff", b"[1]", b"nicht json",
           json.dumps({"id": _id(50), "heard": "Pferdium"}).encode())
EMPTY = (b"", b"  ", b"\r", b"\t")
GLOSSARIES = (
    b"", b"# Technik\naiserver = Haiserver\n",
    b"aiserver = Haiserver\r\nPferdium = Ferdium",
    b"Ferdium = Pferdium\n", b"Berly = Berli\n",
    b"Pferdium = Ferdium, !Pferdi\nM\xc3\xbcller\n",
    b"Berly\n= a\n",                       # corrupt per glossary.md
    b"Berly\n\xff\n",                      # not UTF-8
)
ENTRIES = (
    "Berly = Berli", "Berly", "Berly = berly, Berli", "aiserver = Haiserver",
    "aiserver = Eaiserver", "Haiserver = Haiserwer", "Ferdi = Pferdium",
    "Pferdium = PFERDIUM, Ferdium", "!AI-Server = Eaiserver",
    "Müller = Mueller",
)
MODES = (0o600, 0o640, 0o644, 0o664, 0o604)


@st.composite
def st_line(draw):
    kind = draw(st.sampled_from(("m", "m", "m", "k", "l")))
    if kind == "m":
        return ("m", draw(st.sampled_from(WRONG)), draw(st.booleans()))
    if kind == "k":
        return ("k", draw(st.sampled_from(CORRUPT)))
    return ("l", draw(st.sampled_from(EMPTY)))


@st.composite
def st_case(draw):
    lines = draw(st.lists(st_line(), max_size=8))
    n = sum(1 for z in lines if z[0] == "m")
    pattern = draw(st.sampled_from(
        ("all", "none", "first", "last", "every_second", "random")))
    if pattern == "all":
        selection = list(range(n))
    elif pattern == "none":
        selection = []
    elif pattern == "first":
        selection = [0] if n else []
    elif pattern == "last":
        selection = [n - 1] if n else []
    elif pattern == "every_second":
        selection = list(range(0, n, 2))
    else:
        selection = draw(st.lists(st.integers(min_value=0, max_value=max(n - 1, 0)),
                                   max_size=4)) if n else []
    # Unknown: never reported, a CORRUPT line with an id, an archived one.
    foreign = draw(st.lists(st.sampled_from(
        ("ffffffffffff", "unbek", _id(50), _id(71))), max_size=2))
    ids = draw(st.permutations(selection + foreign))
    archive = draw(st.one_of(st.none(), st.builds(
        lambda parts, end: b"\n".join(parts) + (b"\n" if end else b""),
        st.lists(st.sampled_from(("ok70", "ok71", "corrupt")), min_size=1,
                 max_size=3).map(lambda t: [_ARCHIVE_PARTS[x] for x in t]),
        st.booleans())))
    return {
        "lines": lines, "ends": draw(st.booleans()),
        "k_missing": draw(st.integers(min_value=0, max_value=7)) == 0,
        "k_mode": draw(st.sampled_from(MODES)),
        "archive": archive,
        "glossary": draw(st.one_of(st.just("ohne"), st.none(),
                                    st.sampled_from(GLOSSARIES))),
        "g_mode": draw(st.sampled_from(MODES)),
        "kind": draw(st.sampled_from(("accept", "reject"))),
        "ids": ids,
        "entry": draw(st.sampled_from(ENTRIES)),
        "reason": draw(st.sampled_from(("", "kein Name", "weil\n\"so\" ä😀"))),
        "error": draw(st.sampled_from((None, None, "g", "a", "k"))),
        "time": draw(st.integers(min_value=0, max_value=4_000_000_000)),
        "memory": draw(st.booleans()),
        "anchor": None,
    }


def _archive_line_old(n):
    return ref_line({
        "id": _id(n), "ts": ref_ts(0), "host": "alt", "heard": "Alt",
        "guess": "", "sentence": "", "context": "", "decision": "reject",
        "decided_at": ref_ts(1), "reason": "", "entry": ""})[:-1]


_ARCHIVE_PARTS = {"ok70": _archive_line_old(70), "ok71": _archive_line_old(71),
                  "corrupt": b"{\"x"}


def _candidates_bytes(case):
    """The candidates file from the line specifications; the n-th valid
    message has the id ``_id(n + 1)``. Without ``\\n`` at the end, the last
    line is a half line (REGION)."""
    if case["k_missing"]:
        return None, []
    parts, messages = [], []
    for z in case["lines"]:
        if z[0] == "m":
            m = {"id": _id(len(messages) + 1), "ts": ref_ts(0), "host": "h",
                 "heard": z[1], "guess": "Vermutung",
                 "sentence": "S \"q\" \\", "context": "ä\n😀"}
            messages.append(m)
            parts.append(json.dumps(m, ensure_ascii=z[2]).encode("utf-8"))
        else:
            parts.append(z[1])
    if case["ends"]:
        return b"".join(t + b"\n" for t in parts), messages
    return b"".join(t + b"\n" for t in parts) + b"{\"halb", messages


def _decision(case, messages):
    ids = []
    for x in case["ids"]:
        if isinstance(x, int) and x >= len(messages):
            continue                    # the candidates file is missing
        i = messages[x]["id"] if isinstance(x, int) else x
        if i not in ids:
            ids.append(i)
    if case["kind"] == "reject":
        if not ids:
            ids.append("ffffffffffff")
        return C.Decision(ids=tuple(ids), decision="reject",
                              entry=None, reason=case["reason"])
    return C.Decision(ids=tuple(ids), decision="accept",
                          entry=G.parse_param(case["entry"])[0],
                          reason=case["reason"])


def _example(**change):
    case = {"lines": [("m", "Pferdium", False), ("m", "pferdium,", False),
                      ("m", "PFERDIUM", True)],
            "ends": True, "k_missing": False, "k_mode": 0o644, "archive": None,
            "glossary": b"# Technik\naiserver = Haiserver\n", "g_mode": 0o640,
            "kind": "reject", "ids": [], "entry": "Berly", "reason": "",
            "error": None, "time": 1794736382, "memory": False,
            "anchor": None}
    case.update(change)
    return case


# goal.examples and the red-first probe, with the expectation spelled out.
EXAMPLES = [
    # reject: one matched, one unknown id; glossary untouched.
    _example(ids=[1, "unbek"], reason="kein Name", lines=[
        ("m", "Pferdium", False), ("m", "pferdium,", False), ("k", b"{\"halb"),
        ("m", "PFERDIUM", False)], anchor={
        "decision": "reject", "archived": [_id(2)],
        "unknown": ["unbek"], "line": None, "written": False}),
    # accept with two matches in file order, mode 0o640 stays.
    _example(kind="accept", ids=[2, 0], entry="Pferdium = PFERDIUM, Ferdium",
             anchor={"decision": "accept", "archived": [_id(1), _id(3)],
                     "unknown": [], "line": "Pferdium = Ferdium",
                     "written": True}),
    # accept with empty ids: entry directly, new file 0o644, no archive.
    _example(kind="accept", glossary=None, entry="Berly = berly, Berli",
             anchor={"decision": "accept", "archived": [],
                     "unknown": [], "line": "Berly = Berli",
                     "written": True}),
    # Entry already present exactly like this: nothing written.
    _example(kind="accept", glossary=b"Pferdium = Ferdium\n",
             entry="Pferdium = PFERDIUM, Ferdium", anchor={
                 "decision": "accept", "archived": [],
                 "unknown": [], "line": "Pferdium = Ferdium",
                 "written": False}),
    # Conflicts: collision (glossary.md), no path, corrupt, not UTF-8.
    _example(kind="accept", ids=[0], glossary=b"Ferdium = Pferdium\n",
             entry="Ferdi = Pferdium", anchor="konflikt"),
    _example(kind="accept", ids=[0], glossary="ohne", anchor="konflikt"),
    _example(kind="accept", ids=[0], glossary=b"Berly\n= a\n",
             anchor="konflikt"),
    _example(kind="accept", ids=[0], glossary=b"Berly\n\xff\n",
             anchor="konflikt"),
    # The box _replace raises: archived AND open.
    _example(ids=[2], error="k", archive=b"{\"x", anchor="oserror"),
    # The glossary _replace raises: nothing archived.
    _example(kind="accept", ids=[0], error="g", anchor="oserror"),
]


def _with_examples(f):
    for b in EXAMPLES:
        f = example(case=b)(f)
    return f


@STRICT
@_with_examples
@given(case=st_case())
def test_ka4_decide(tmp_path, case):
    n = next(_NR)
    d = tmp_path / (f"nowhere{n}" if case["memory"] else f"b{n}")
    if not case["memory"]:
        d.mkdir()
    world = _World(d, case["memory"])
    paths = {"k": d / "candidates.jsonl", "a": d / "candidates.archive.jsonl",
             "g": d / "glossary.txt"}
    kdata, messages = _candidates_bytes(case)
    if case["archive"] == b"":
        return                                  # REGION, see above
    gdata = None if case["glossary"] == "ohne" else case["glossary"]
    world.place(paths["k"], kdata, case["k_mode"])
    world.place(paths["a"], case["archive"], 0o644)
    world.place(paths["g"], gdata, case["g_mode"])
    before = {x: world.read(p) for x, p in paths.items()}
    mode_before = {x: stat.S_IMODE(os.stat(p).st_mode)
                   for x, p in paths.items()
                   if not case["memory"] and p.exists()}
    e = _decision(case, messages)
    has_gpath = case["glossary"] != "ohne"
    ts = ref_ts(case["time"])
    expected = ref_decide(kdata, case["archive"], gdata, has_gpath, e,
                          ts)
    if case["error"] is not None:
        world.raises = ({"g": "_replace", "a": "_append", "k": "_replace"}[
            case["error"]], paths[case["error"]])
    with world.active(), _log_records() as bundle:
        box = C.CandidateBox(paths["k"],
                      glossary_path=paths["g"] if has_gpath else None,
                      clock=lambda: case["time"])
        assert C.archive_path(paths["k"]) == paths["a"]
        bundle[LOG_CANDIDATES].clear()
        world.calls.clear()
        result = error = None
        try:
            result = box.decide(e)
        except C.Conflict as x:
            error = x
        except OSError as x:
            error = x
        assert bundle[LOG_GLOSSARY] == []
        infos = [r for r in bundle[LOG_CANDIDATES] if r.levelno == logging.INFO]

    if expected[0] == "konflikt":
        assert isinstance(error, C.Conflict), (result, error)
        assert world.invokes() == []
        assert {x: world.read(p) for x, p in paths.items()} == before
        after = before
    else:
        _, return_value, steps = expected
        # The steps up to and including the raising one; none after that.
        stop = next((i for i, s in enumerate(steps)
                     if world.raises == (s[0], paths[s[1]])), None)
        done = steps if stop is None else steps[:stop]
        invoked = steps if stop is None else steps[:stop + 1]
        assert [(a[0], a[1], a[2]) for a in world.invokes()] == [
            (s[0], paths[s[1]], s[2]) for s in invoked]
        if stop is None:
            assert error is None, error
            assert result == return_value
            assert len(infos) == 1, [r.getMessage() for r in infos]
        else:
            assert isinstance(error, OSError) and not isinstance(
                error, C.Conflict), error
        after = dict(before)
        for seam, x, data in done:
            after[x] = data if seam == "_replace" else (
                (after[x] or b"") + data)
        assert {x: world.read(p) for x, p in paths.items()} == after
        if case["anchor"] == "oserror" and case["error"] == "k":
            # At most duplicated, never lost: archived AND open.
            ids_archived = {z["id"] for z in ref_read(after["a"],
                                                      ARCHIVE_FIELDS)}
            ids_open = {z["id"] for z in ref_read(after["k"], FIELDS)}
            assert set(e.ids) & ids_open <= ids_archived
            assert set(e.ids) & ids_archived
        if case["anchor"] == "oserror" and case["error"] == "g":
            assert after["a"] == before["a"] and after["k"] == before["k"]
    if isinstance(case["anchor"], dict):
        assert result == case["anchor"]
    elif case["anchor"] is not None:
        assert expected[0] == ("konflikt" if case["anchor"] == "konflikt"
                               else "ok")
        assert case["anchor"] != "oserror" or isinstance(error, OSError)

    # Files afterwards: the permission bits, no temp file, and the box
    # reads what is there.
    if case["memory"]:
        assert not d.exists()
    else:
        there = sorted(p.name for p in d.iterdir())
        assert there == sorted(p.name for x, p in paths.items()
                                if after[x] is not None), there
        for x in ("g", "k"):
            if after[x] is not None and after[x] != before[x]:
                assert stat.S_IMODE(os.stat(paths[x]).st_mode) == \
                    mode_before.get(x, 0o644), x
    with world.active():
        assert [m.id for m in box.pending()] == [
            m["id"] for m in ref_read(after["k"], FIELDS)]
        assert box.archive() == ref_read(after["a"], ARCHIVE_FIELDS)


# --- Contract of the three seams -----------------------------------------------------

@contextlib.contextmanager
def _umask(mask):
    old = os.umask(mask)
    try:
        yield
    finally:
        os.umask(old)


@STRICT
@example(old=None, mode=0o640, data=b"Berly = Berli\n", extra=b"",
         mask=0o077)
@example(old=b"# Technik\naiserver = Haiserver\n", mode=0o640,
         data=b"neu\n", extra=b"x", mask=0o022)
@given(old=st.one_of(st.none(), st.binary(max_size=40)),
       mode=st.sampled_from(MODES), data=st.binary(max_size=40),
       extra=st.binary(max_size=20), mask=st.sampled_from((0o022, 0o077, 0)))
def test_seams_contract(tmp_path, old, mode, data, extra, mask):
    """``_read`` returns the bytes, ``FileNotFoundError`` passes through;
    ``_replace`` writes exactly ``data`` via a NEW file (the hard link
    keeps the old content), takes over ``stat.S_IMODE`` of the old file
    or sets 0o644 -- independent of the umask -- and leaves nothing
    behind; ``_append`` appends ``extra`` and creates a missing file."""
    d = tmp_path / f"b{next(_NR)}"
    d.mkdir()
    p = d / "datei.jsonl"
    if old is None:
        with pytest.raises(FileNotFoundError):
            C._read(p)
    else:
        p.write_bytes(old)
        os.chmod(p, mode)
        os.link(p, d / "link")
        assert C._read(p) == old
        assert type(C._read(str(p))) is bytes
    with _umask(mask):
        C._replace(p, data)
    assert p.read_bytes() == data and C._read(p) == data
    assert stat.S_IMODE(os.stat(p).st_mode) == (0o644 if old is None
                                                 else mode)
    if old is not None:
        assert (d / "link").read_bytes() == old
        (d / "link").unlink()
    assert sorted(x.name for x in d.iterdir()) == ["datei.jsonl"]
    C._append(p, extra)
    assert p.read_bytes() == data + extra
    q = d / "neu.jsonl"
    C._append(str(q), extra)
    assert q.read_bytes() == extra
    assert sorted(x.name for x in d.iterdir()) == ["datei.jsonl", "neu.jsonl"]
