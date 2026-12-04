# reason: KA-3
"""Covering the two checks on raw bytes (candidates.md,
"Accept: checking the report request" and "Decide", as of 2026-11-15).

KA-3  ``check_report(body)`` returns ``(host, candidates)`` if and only if
      the body is UTF-8-JSON of an object within the limits -- stripped,
      missing and ``null`` fields ``""``, unknown keys ignored,
      order preserved; ``check_decision(body)`` returns if and only if
      a ``Decision`` (ids stripped and deduplicated, entry EXACTLY ONE
      entry from ``G.parse_param``). Any other body raises
      ``CandidateError``; no file seam is called; the constants
      ``MAX_PER_REQUEST`` and ``MAX_CHARS`` are read on EVERY call as
      module attributes (metamorphic: patched -> the limit moves with it).

ORACLE: ``ref_request`` and ``ref_decision`` are written NEW from
candidates.md; ``G.normalize`` (empty normal form) and
``G.parse_param`` ("exactly one entry") are allowed oracle
(candidates.md, Invariants: same function). The examples from
the red-first probe stand as fixed start cases
(``@example``) with WRITTEN-OUT expected values in ``ANCHOR_*``
(docs/architecture/testing.md: alongside the differential at least one
anchor); the test checks both there: the reference and the anchor.

The message of a ``CandidateError`` is contract only insofar as it names
the field (for a candidate or an id with index):
the test requires that it contains the name AND index of ONE of the
violated fields.

REGION, deliberately restricted, and WHY:
* No body with UTF-8-BOM: whether ``\\ufeff{...}`` is "UTF-8-JSON",
  candidates.md leaves open (RFC 8259 allows both). A UTF-16 body WITH BOM
  is however certainly not UTF-8 and belongs to the region.
* No surrogate escapes (``\\ud800``) and no duplicate keys in the JSON.
* ``reason`` carries no whitespace at the edges: whether ``reason`` is
  stripped, KA-3 does not say (it names stripping only for ids and entry).
"""

import contextlib
import dataclasses
import json

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from sttich import glossary as G
from sttich import candidates as C

LIMITS = {"host": 64, "heard": 200, "guess": 200, "sentence": 1000,
          "context": 2000, "id": 64, "entry": 1000, "reason": 1000}
MAX_PER_REQUEST = 1000
OPTIONAL = ("guess", "sentence", "context")
DECISIONS = ("accept", "reject")
SEAMS = ("_read", "_append", "_replace")

LOOSE = settings(suppress_health_check=[
    HealthCheck.too_slow, HealthCheck.data_too_large])


def D(o):
    return json.dumps(o, ensure_ascii=False).encode("utf-8")


# --- Reference from candidates.md ---------------------------------------------

def _object(body):
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return None
    try:
        o = json.loads(text)
    except ValueError:
        return None
    return o if isinstance(o, dict) else None


def _text(value, limit, required):
    """(ok, stripped): missing/None only without required as "", otherwise
    a string with at most ``limit`` code points after stripping,
    non-empty if required."""
    if value is None:
        return (not required), ""
    if not isinstance(value, str):
        return False, None
    s = value.strip()
    if (required and not s) or len(s) > limit:
        return False, None
    return True, s


def ref_request(body, limits, max_n):
    """``("ok", host, [field-tuples])`` or ``("broken", violated)`` with
    the list of violated fields as (name, index or None)."""
    o = _object(body)
    if o is None:
        return ("broken", [])
    violated = []
    ok, host = _text(o.get("host"), limits["host"], True)
    if not ok:
        violated.append(("host", None))
    items = o.get("candidates")
    if not isinstance(items, list) or len(items) > max_n:
        violated.append(("candidates", None))
        return ("broken", violated)
    out = []
    for i, c in enumerate(items):
        if not isinstance(c, dict):
            violated.append(("candidates", i))
            continue
        ok, value = _text(c.get("heard"), limits["heard"], True)
        if not ok or not G.normalize(value):
            violated.append(("heard", i))
        fields = [value]
        for f in OPTIONAL:
            ok, value = _text(c.get(f), limits[f], False)
            if not ok:
                violated.append((f, i))
            fields.append(value)
        out.append(tuple(fields))
    if violated:
        return ("broken", violated)
    return ("ok", host, out)


def ref_decision(body, limits, max_n):
    """``("ok", ids, decision, entry, reason)`` or ``("broken",
    violated)``."""
    o = _object(body)
    if o is None:
        return ("broken", [])
    violated = []
    raw = o.get("ids")
    ids = []
    if raw is not None:
        if not isinstance(raw, list) or len(raw) > max_n:
            violated.append(("ids", None))
        else:
            for i, x in enumerate(raw):
                ok, s = _text(x, limits["id"], True)
                if not ok:
                    violated.append(("ids", i))
                elif s not in ids:
                    ids.append(s)
    e = o.get("decision")
    e = e.strip() if isinstance(e, str) else None
    if e not in DECISIONS:
        violated.append(("decision", None))
        if "entry" in o:
            # Without a valid decision, even a hint at entry
            # is a fitting message.
            violated.append(("entry", None))
    entry = None
    raw_entry = o.get("entry")
    if e == "accept":
        ok, s = _text(raw_entry, limits["entry"], True)
        if ok:
            try:
                entries = G.parse_param(s)
            except G.GlossaryError:
                entries = []
            if len(entries) == 1:
                entry = entries[0]
            else:
                violated.append(("entry", None))
        else:
            violated.append(("entry", None))
    elif e == "reject":
        if raw_entry is not None and not (
                isinstance(raw_entry, str) and not raw_entry.strip()):
            violated.append(("entry", None))
        if raw is not None and isinstance(raw, list) and not raw:
            violated.append(("ids", None))
        if raw is None:
            violated.append(("ids", None))
    g = o.get("reason")
    if g is None:
        reason = ""
    elif isinstance(g, str) and len(g) <= limits["reason"]:
        reason = g
    else:
        violated.append(("reason", None))
    if violated:
        return ("broken", violated)
    return ("ok", tuple(ids), e, entry, reason)


# --- Utilities -----------------------------------------------------------------

@contextlib.contextmanager
def _patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _forbidden(name):
    def f(*a, **kw):
        raise AssertionError(f"check touches the file seam {name}{a}")
    return f


@contextlib.contextmanager
def _configured(limits, max_n):
    """Constants set at runtime and seams locked: a check calls no file
    seam (KA-3, state predicate)."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(C, "MAX_CHARS", dict(limits)))
        stack.enter_context(_patched(C, "MAX_PER_REQUEST", max_n))
        for n in SEAMS:
            stack.enter_context(_patched(C, n, _forbidden(n)))
        yield


def _message_names(message, violated):
    """The message names the name (and, where there is one, index) of ONE
    of the violated fields; for a body without an object nothing is
    required."""
    if not violated:
        return True
    return any(name in message and (i is None or str(i) in message)
               for name, i in violated)


# --- Generators ----------------------------------------------------------------

CHARS = st.one_of(st.sampled_from("äöüßÄ😀\"\\ \x85-.,;=!#"),
                  st.characters(codec="utf-8"))
WHITESPACE = st.sampled_from(("", " ", "  ", "\t", "\n", "\r\n", "　",
                              "\x1c", "\x85", " ", "\xa0"))
EDGE = "aZäß😀x"
_MISSING = object()          # "key missing" in the generator


@st.composite
def st_limits(draw):
    """The constants: the start values from candidates.md or set small
    (metamorphic: the limit moves with it)."""
    if draw(st.booleans()):
        return dict(LIMITS), MAX_PER_REQUEST
    small = {k: draw(st.integers(min_value=1, max_value=12))
             for k in LIMITS}
    small["entry"] = draw(st.integers(min_value=5, max_value=40))
    return small, draw(st.integers(min_value=1, max_value=4))


def _length(draw, limit):
    """A length in code points: at the limit, one over, or free."""
    return draw(st.one_of(
        st.just(limit), st.just(limit + 1),
        st.integers(min_value=1, max_value=min(limit, 30))))


def _core(draw, n, edge=EDGE):
    """Stripped text with exactly ``n`` code points (edges without
    whitespace)."""
    r = draw(st.sampled_from(edge))
    if n == 1:
        return r
    piece = draw(st.text(CHARS, min_size=1, max_size=5))
    return r + (piece * n)[:n - 2] + r


def _padded(draw, s):
    return draw(WHITESPACE) + s + draw(WHITESPACE)


WRONG_TYPES = st.sampled_from((5, 1.5, True, False, ["x"], {"a": "b"}, []))


@st.composite
def st_value(draw, limit, edge=EDGE, required=True):
    """A value for a text field: missing, null, "", only whitespace, wrong
    type, or text at/over/under the limit, with whitespace at the edges."""
    kind = draw(st.sampled_from(
        ("text", "text", "text", "text", "missing", "null", "empty",
         "space", "type")))
    if kind == "missing":
        return _MISSING
    if kind == "null":
        return None
    if kind == "empty":
        return ""
    if kind == "space":
        return draw(WHITESPACE) + draw(WHITESPACE)
    if kind == "type":
        return draw(WRONG_TYPES)
    return _padded(draw, _core(draw, _length(draw, limit), edge))


def _set(o, key, value):
    if value is not _MISSING:
        o[key] = value
    return o


@st.composite
def st_invalid(draw, limit):
    kind = draw(st.sampled_from(("value", "value", "punctuation")))
    if kind == "punctuation":
        return _padded(draw, draw(st.sampled_from(
            ("...", "--", "-", "„“", "!?", "· ·"))))
    return draw(st_value(limit, edge="aZäßx"))


@st.composite
def st_candidate(draw, limits):
    if draw(st.integers(min_value=0, max_value=15)) == 0:
        return draw(st.sampled_from(("x", 5, None, ["heard"])))
    c = _set({}, "heard", draw(st_invalid(limits["heard"])))
    for f in OPTIONAL:
        _set(c, f, draw(st_value(limits[f])))
    if draw(st.booleans()):
        c[draw(st.sampled_from(("y", "count", "wrong")))] = 2
    return c


def _raw_bytes(draw, o):
    """The object as body -- mostly UTF-8-JSON, otherwise wrapped broken."""
    kind = draw(st.sampled_from(
        ("json", "json", "json", "json", "json", "ascii", "list", "number",
         "string", "not_json", "utf8", "utf16")))
    if kind == "json":
        return D(o)
    if kind == "ascii":
        return json.dumps(o).encode("ascii")
    if kind == "list":
        return D([o])
    if kind == "number":
        return b"5"
    if kind == "string":
        return D("host")
    if kind == "not_json":
        return draw(st.sampled_from((b"nicht json", b"", b"{", D(o)[:-1])))
    if kind == "utf8":
        return b"\xff\xfe" + D(o)
    return json.dumps(o, ensure_ascii=False).encode("utf-16")


@st.composite
def st_request(draw):
    limits, max_n = draw(st_limits())
    o = _set({}, "host", draw(st_value(limits["host"])))
    kind = draw(st.sampled_from(("list", "list", "list", "full",
                                 "over", "missing", "type")))
    if kind == "list":
        n = draw(st.integers(min_value=0, max_value=min(max_n, 5)))
        o["candidates"] = [draw(st_candidate(limits)) for _ in range(n)]
    elif kind in ("full", "over"):
        # MAX_PER_REQUEST and one over; the elements are copies of ONE
        # valid candidate, so that only the count decides.
        n = max_n + (kind == "over")
        o["candidates"] = [{"heard": "Pferdium"}] * n
    elif kind == "type":
        o["candidates"] = draw(st.sampled_from(({}, "x", 5, None)))
    if draw(st.booleans()):
        o[draw(st.sampled_from(("x", "Host", "token")))] = 1
    return _raw_bytes(draw, o), limits, max_n


ENTRIES = st.sampled_from((
    "Berly = Berli", "Berly", "!AI-Server = Eaiserver",
    "Pferdium = Ferdium, !Pferdi", "Müller = Mueller", "  Ölwerk = Oelwerk  ",
    "# x", "a = b; c", "a; b", "= a", "a = ,b", "X = !", "!", "...", ";",
    "Kai = Kei;", ";Kai = Kei", "Name = Variante = mit Gleich",
))


@st.composite
def st_ids(draw, limits, max_n):
    kind = draw(st.sampled_from(("list", "list", "list", "missing", "null",
                                 "empty", "type", "full", "over")))
    if kind == "missing":
        return _MISSING
    if kind == "null":
        return None
    if kind == "empty":
        return []
    if kind == "type":
        return draw(st.sampled_from(("a", 5, {"a": 1})))
    if kind in ("full", "over"):
        n = max_n + (kind == "over")
        return ["a00000000001"] * n           # Duplicates count before dedup
    pool = [_core(draw, _length(draw, limits["id"]), "0af")
            for _ in range(draw(st.integers(min_value=1, max_value=3)))]
    out = []
    for _ in range(draw(st.integers(min_value=1,
                                    max_value=min(max_n, 5)))):
        choice = draw(st.integers(min_value=0, max_value=12))
        if choice == 0:
            out.append(draw(st.sampled_from(("", " ", 5, None, ["a"]))))
        else:
            out.append(_padded(draw, draw(st.sampled_from(pool))))
    return out


@st.composite
def st_decision(draw):
    limits, max_n = draw(st_limits())
    o = _set({}, "ids", draw(st_ids(limits, max_n)))
    _set(o, "decision", draw(st.one_of(
        st.sampled_from(DECISIONS),
        st.sampled_from(DECISIONS).flatmap(
            lambda e: st.sampled_from(("", " ", "\t")).map(
                lambda r: r + e + r)),
        st.sampled_from(("Accept", "REJECT", "accept!", "", 5, None,
                         _MISSING)))))
    kind = draw(st.sampled_from(("pool", "pool", "pool", "long", "missing",
                                 "null", "empty", "space", "type")))
    if kind == "pool":
        o["entry"] = _padded(draw, draw(ENTRIES))
    elif kind == "long":
        n = _length(draw, limits["entry"])
        o["entry"] = "Ab = " + "c" * max(n - 5, 1)
    elif kind == "null":
        o["entry"] = None
    elif kind == "empty":
        o["entry"] = ""
    elif kind == "space":
        o["entry"] = draw(WHITESPACE)
    elif kind == "type":
        o["entry"] = draw(WRONG_TYPES)
    g = draw(st.sampled_from(("text", "missing", "null", "type")))
    if g == "text":
        o["reason"] = _core(draw, _length(draw, limits["reason"]))
    elif g == "null":
        o["reason"] = None
    elif g == "type":
        o["reason"] = draw(WRONG_TYPES)
    if draw(st.booleans()):
        o[draw(st.sampled_from(("z", "role", "Ids")))] = 1
    return _raw_bytes(draw, o), limits, max_n


# --- Anchors: examples from candidates.md and the red-first probe -----------------

def _kd(*fields):
    return fields


ANCHOR_REQUEST = {
    D({"host": " laptop ", "x": 1, "candidates": [
        {"heard": " Pferdium, ", "y": 2},
        {"heard": "Ferdi", "guess": None, "sentence": " S ",
         "context": "K\n"}]}):
        ("laptop", [_kd("Pferdium,", "", "", ""), _kd("Ferdi", "", "S", "K")]),
    D({"host": "h", "candidates": []}): ("h", []),
    D({"host": "ä" * 64, "candidates": [
        {"heard": "😀" * 200, "context": "ß" * 2000}]}):
        ("ä" * 64, [_kd("😀" * 200, "", "", "ß" * 2000)]),
    D({"host": "ä" * 65, "candidates": []}): None,
    D({"host": "h", "candidates": [{"heard": "..."}]}): None,
    D({"host": "h", "candidates": [{"heard": "--"}]}): None,
    D({"host": "h", "candidates": [{"heard": "a" * 201}]}): None,
    D({"host": "h", "candidates": [{"heard": "Pferdium"}] * 1001}): None,
    D({"host": "h", "candidates": [{"heard": "Pferdium"}] * 1000}):
        ("h", [_kd("Pferdium", "", "", "")] * 1000),
    D({"host": "h", "candidates": [{"heard": "a"}, {"heard": "a"},
                                   {"heard": "a", "context": ["k"]}]}): None,
    D({"candidates": []}): None,
    D({"host": "  ", "candidates": []}): None,
    D({"host": "h"}): None,
    D({"host": "h", "candidates": {}}): None,
    b"\xff\xfe": None,
    b"nicht json": None,
    b"[1]": None,
}
# The message names field AND index (``candidates[2].heard``): per field a
# broken third candidate behind two valid ones.
for _k in ({}, {"heard": " "}, {"heard": "..."}, {"heard": 5},
           {"heard": "a" * 201}, {"heard": "a", "guess": 5},
           {"heard": "a", "sentence": "s" * 1001},
           {"heard": "a", "context": ["k"]}):
    ANCHOR_REQUEST[D({"host": "h", "candidates": [
        {"heard": "Pferdium"}, {"heard": "Pferdium"}, _k]})] = None

_A = {"decision": "accept", "entry": "Berly"}
ANCHOR_DECISION = {
    D({"ids": [" a ", "b", "a"], "decision": " reject ", "reason": None,
       "z": 1}): ((("a", "b"), "reject", None, "")),
    D({"ids": ["a"], "decision": "reject", "entry": "  ",
       "reason": "weil"}): ((("a",), "reject", None, "weil")),
    D({"decision": "accept", "entry": " Berly = Berli "}):
        ((), "accept", "Berly = Berli", ""),
    D({"ids": None, "decision": "accept",
       "entry": "!AI-Server = Eaiserver"}):
        ((), "accept", "!AI-Server = Eaiserver", ""),
    D({"ids": [], "decision": "accept", "entry": "Berly",
       "reason": "g" * 1000}): ((), "accept", "Berly", "g" * 1000),
    D({"decision": "Accept", "entry": "Berly"}): None,
    D({"decision": "accept"}): None,
    D({"decision": "accept", "entry": "# x"}): None,
    D({"decision": "accept", "entry": "a = b; c"}): None,
    D({"decision": "accept", "entry": "= a"}): None,
    D({"decision": "accept", "entry": "X = !"}): None,
    D({"decision": "accept", "entry": "a" * 1001}): None,
    D({"ids": ["a"], "decision": "reject", "entry": "Berly"}): None,
    D({"ids": [], "decision": "reject"}): None,
    D({"decision": "reject"}): None,
    D({"ids": "a", **_A}): None,
    D({"ids": [1], **_A}): None,
    D({"ids": [" "], **_A}): None,
    D({"ids": ["a" * 65], **_A}): None,
    D({"ids": ["a"] * 1001, **_A}): None,
    D({"reason": 5, **_A}): None,
    D({"reason": "g" * 1001, **_A}): None,
    D({"entry": "Berly"}): None,
    b"\xff": None,
    b"x": None,
}


# A UTF-16 body (with BOM) of an otherwise valid request is not UTF-8:
# broken, even if ``json.loads`` on bytes would accept it.
ANCHOR_REQUEST[json.dumps({"host": "h", "candidates": [
    {"heard": "Pferdium"}]}).encode("utf-16")] = None
ANCHOR_DECISION[json.dumps({"ids": ["a"], "decision": "reject"}
                           ).encode("utf-16")] = None

# Constants set at runtime (red-first probe): (body, limits,
# MAX_PER_REQUEST) -> expected as above.
_SMALL_HOST = dict(LIMITS, host=3)
PATCHED_REQUEST = [
    (D({"host": "abcd", "candidates": []}), _SMALL_HOST, MAX_PER_REQUEST,
     None),
    (D({"host": "abc", "candidates": []}), _SMALL_HOST, MAX_PER_REQUEST,
     ("abc", [])),
    (D({"host": "h", "candidates": [{"heard": "a"}] * 2}), dict(LIMITS), 1,
     None),
    (D({"host": "h", "candidates": [{"heard": "a"}]}), dict(LIMITS), 1,
     ("h", [_kd("a", "", "", "")])),
    (D({"host": "h", "candidates": [{"heard": "abc", "sentence": "1234"}]}),
     dict(LIMITS, heard=3, sentence=3), MAX_PER_REQUEST, None),
]
PATCHED_DECISION = [
    (D({"ids": ["a", "b"], "decision": "reject"}), dict(LIMITS), 1,
     None),
    (D({"ids": ["a", "a"], "decision": "reject"}), dict(LIMITS), 1,
     None),
    (D({"ids": ["a"], "decision": "reject"}), dict(LIMITS), 1,
     (("a",), "reject", None, "")),
    (D({"ids": ["abcd"], "decision": "reject"}), dict(LIMITS, id=3),
     MAX_PER_REQUEST, None),
    (D({"decision": "accept", "entry": "Ab = cdef"}),
     dict(LIMITS, entry=8), MAX_PER_REQUEST, None),
    (D({"ids": ["a"], "decision": "reject", "reason": "wxyz"}),
     dict(LIMITS, reason=3), MAX_PER_REQUEST, None),
]


def _with_anchor(anchor, patched):
    def deco(f):
        for body in anchor:
            f = example(case=(body, dict(LIMITS), MAX_PER_REQUEST))(f)
        for body, limits, max_n, _ in patched:
            f = example(case=(body, limits, max_n))(f)
        return f
    return deco


NO_ANCHOR = object()


def _anchor(anchor, patched, body, limits, max_n):
    """The written-out expected value for this case, if there is one;
    ``NO_ANCHOR`` otherwise."""
    for b, l, n, expected in patched:
        if (b, l, n) == (body, limits, max_n):
            return expected
    if (limits, max_n) == (LIMITS, MAX_PER_REQUEST) and body in anchor:
        return anchor[body]
    return NO_ANCHOR


# --- KA-3: check_request ---------------------------------------------------------

@LOOSE
@_with_anchor(ANCHOR_REQUEST, PATCHED_REQUEST)
@given(case=st_request())
def test_ka3_check_request(case):
    body, limits, max_n = case
    expected = ref_request(body, limits, max_n)
    with _configured(limits, max_n):
        try:
            host, candidates = C.check_report(body)
        except C.CandidateError as error:
            assert expected[0] == "broken", (expected, str(error))
            assert _message_names(str(error), expected[1]), \
                (str(error), expected[1])
            result = None
        else:
            assert expected[0] == "ok", (expected, host, candidates)
            assert type(candidates) is list
            assert all(type(k) is C.Candidate for k in candidates)
            assert host == expected[1]
            assert [dataclasses.astuple(k) for k in candidates] == expected[2]
            result = (host, [dataclasses.astuple(k) for k in candidates])
    anchor = _anchor(ANCHOR_REQUEST, PATCHED_REQUEST, body, limits, max_n)
    if anchor is not NO_ANCHOR:
        assert result == anchor


# --- KA-3: check_decision ------------------------------------------------------

@LOOSE
@_with_anchor(ANCHOR_DECISION, PATCHED_DECISION)
@given(case=st_decision())
def test_ka3_check_decision(case):
    body, limits, max_n = case
    expected = ref_decision(body, limits, max_n)
    with _configured(limits, max_n):
        try:
            e = C.check_decision(body)
        except C.CandidateError as error:
            assert expected[0] == "broken", (expected, str(error))
            assert _message_names(str(error), expected[1]), \
                (str(error), expected[1])
            result = None
        else:
            assert expected[0] == "ok", (expected, e)
            assert type(e) is C.Decision
            assert type(e.ids) is tuple
            assert (e.ids, e.decision, e.entry, e.reason) == expected[1:]
            result = (e.ids, e.decision,
                      None if e.entry is None else G.entry_line(e.entry),
                      e.reason)
    anchor = _anchor(ANCHOR_DECISION, PATCHED_DECISION, body, limits,
                     max_n)
    if anchor is not NO_ANCHOR:
        assert result == anchor
        if anchor is not None and anchor[2] is not None:
            # The anchor names the entry as a line; the entry is exactly
            # the ONE from parse_param.
            assert e.entry == G.parse_param(anchor[2])[0]
