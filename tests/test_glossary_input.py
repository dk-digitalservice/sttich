# why: GL-5, GL-6, GL-13, contract G.Entry, contract G.GlossaryError,
# contract G.parse_file, contract G.parse_param, contract G.merge,
# contract G.FileGlossary
"""Input: format, union and the file in service (docs/architecture/glossary.md).

GL-5  ``parse_file`` and ``parse_param`` over the file and the parameter form
      of the same list (round trip), broken input raises ``GlossaryError``
      for the WHOLE input, empty input yields ``[]``; ``merge`` unions by
      name normal form and warns exactly when a variant normal form occurs
      under two names.
GL-6  ``FileGlossary``: one ``_stat`` per ``entries()``, reading only on a
      changed stamp, the last good version, exactly one warning per state
      change, ONE lock.

ORACLE: ``ref_normalize`` and the union are written NEW from glossary.md and
never import from ``sttich`` (lesson AE-8). The parsers check the round trip
against a list built in the test: the test RENDERS the list into both forms
and expects it back. The file behaviour runs only under ``tmp_path`` with
set timestamps (``os.utime``) and counted hooks ``G._stat`` / ``G._read_text``;
threads hang on events, every wait has a time limit
(docs/architecture/testing.md, concurrency). Warnings are checked by level
and NUMBER, never by wording (message texts, testing.md).

REGION, deliberately limited, and WHY:
* Empty lines and empty parameter entries are truly empty (``""``), never
  just blank: glossary.md names "blank lines" and "empty entries", but leaves
  open whether " " is a blank line or an entry with an empty name (hence
  broken). We decide that, not this test.
* Names and variants carry no ``;``, no line break and no ``,``; the name no
  ``=`` and no ``#`` as the first character -- those are the separators of
  the two forms, not domain prohibitions.
* A second change AFTER broken to broken again (new stamp, still broken)
  does not occur in the state sequence: glossary.md says "exactly one
  warning per state change" and leaves open whether a second broken content
  is a new change.

EXTENDED (``!`` marking per spelling, glossary.md state 2026-10-19).
Everything above the marking section below keeps its references as the
oracle for GL-13 (without marking as before). Changed above is only what the
change brought: ``_entry`` builds ``Entry`` with ``literal`` ``False``
everywhere; the generators for UNMARKED spellings no longer produce a
leading ``!`` (the alphabet ``FIELD`` contains ``!``, and ``!abc`` has been
a marked ``abc`` since 2026-10-19 -- excluded like the leading ``#``
before); the contract of ``Entry`` has five fields. The marking section
below writes ``ref_verbatim`` and the union with marking NEW from
glossary.md (never from ``sttich``) and uses ``ref_normalize`` and
``ref_conflicts`` from above (the warning is unchanged: normal form, marked
ones counted).
"""

import collections
import contextlib
import dataclasses
import itertools
import logging
import os
import threading
import unicodedata

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from sttich import glossary as G

LOGGER = "sttich.glossary"


# --- Reference from glossary.md, written NEW here (lesson AE-8) --------------

def ref_normalize(s):
    """glossary.md, "normal form": ``s.lower()``, then every character out
    whose Unicode category starts with P or Z or for which ``str.isspace()``
    holds.
    """
    return "".join(
        z for z in s.lower()
        if unicodedata.category(z)[0] not in "PZ" and not z.isspace()
    )


def ref_merge(request, file):
    """Request first, then file, each in line order; the same name normal
    form is ONE entry with the variant union (de-duplicated by normal form,
    own name out); spelling, source and line from the first occurrence.
    Return as tuples, so nothing from sttich is needed."""
    ordered = (sorted(request, key=lambda e: e.line)
               + sorted(file, key=lambda e: e.line))
    groups = collections.OrderedDict()
    for e in ordered:
        groups.setdefault(ref_normalize(e.name), []).append(e)
    out = []
    for key, group in groups.items():
        first = group[0]
        seen = {key}
        variants = []
        for e in group:
            for v in e.variants:
                nf = ref_normalize(v)
                if nf in seen:
                    continue
                seen.add(nf)
                variants.append(v)
        out.append((first.name, tuple(variants), first.source, first.line))
    return out


def ref_conflicts(merged):
    """(Pairs, conflict places) of the union warning: the same variant
    normal form under two names, or a variant equal to the ``name`` of
    ANOTHER entry. Only the normal form is compared."""
    pairs = 0
    places = 0
    for i in range(len(merged)):
        for j in range(i + 1, len(merged)):
            vi = {ref_normalize(v) for v in merged[i][1]}
            vj = {ref_normalize(v) for v in merged[j][1]}
            ni = ref_normalize(merged[i][0])
            nj = ref_normalize(merged[j][0])
            conflict = (vi & vj) | (vi & {nj}) | (vj & {ni})
            if conflict:
                pairs += 1
                places += len(conflict)
    return pairs, places


# --- Tools -------------------------------------------------------------------

Raw = collections.namedtuple("Raw", "name variants source line")


def _entry(raw):
    """Without marking: ``literal`` ``False`` everywhere (GL-13)."""
    return G.Entry(
        name=raw.name,
        variants=tuple(raw.variants),
        source=raw.source,
        line=raw.line,
        literal=(False,) * (1 + len(raw.variants)),
    )


def _tuple4(entry):
    return (entry.name, entry.variants, entry.source, entry.line)


class _Collector(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.NOTSET)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@contextlib.contextmanager
def _log_records(name=LOGGER, level=logging.INFO):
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


@contextlib.contextmanager
def _patched(obj, name, value):
    """``setattr`` with undo (not ``monkeypatch``: function-scoped)."""
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _by_level(records, level):
    return [r for r in records if r.levelno == level]


# --- Generators for the two forms ---------------------------------------------

FIELD = "abcdefgikoprstuvyäöüß0123456789 -.()!#"
PADDING = ("", " ", "  ", "\t")
BROKEN = ("= a", "  = a", "a = ,b", "a = b,", "--- = x", "...", "=")


def _fits_as_field(s):
    """Unmarked spelling: not empty, without edge whitespace, and since
    2026-10-19 without a leading ``!`` (that would be the marking)."""
    return s != "" and s == s.strip() and s[0] != "!"


def _fits_as_name(s):
    return _fits_as_field(s) and s[0] != "#" and ref_normalize(s) != ""


st_name_field = st.text(alphabet=FIELD, min_size=1, max_size=9).filter(_fits_as_name)
st_variant_field = st.text(
    alphabet=FIELD + "=", min_size=1, max_size=9
).filter(_fits_as_field)
st_comment = st.text(alphabet=FIELD + "=", max_size=8).map(lambda s: "#" + s)


@st.composite
def st_entry_item(draw):
    """An entry line with arbitrary whitespace around ``=``, around ``,`` and
    at the edges -- plus the entry that MUST come out of it."""
    name = draw(st_name_field)
    variants = tuple(draw(st.lists(st_variant_field, max_size=3)))
    parts = [draw(st.sampled_from(PADDING)), name,
             draw(st.sampled_from(PADDING))]
    if variants:
        parts.append("=")
        for i, v in enumerate(variants):
            if i:
                parts.append(",")
            parts.append(draw(st.sampled_from(PADDING)))
            parts.append(v)
            parts.append(draw(st.sampled_from(PADDING)))
    return ("entry", "".join(parts), name, variants)


@st.composite
def st_items(draw, max_items=5):
    """Sequence of blank lines, comments and entries."""
    out = []
    for _ in range(draw(st.integers(min_value=0, max_value=max_items))):
        kind = draw(st.sampled_from(("blank", "comment", "entry", "entry")))
        if kind == "blank":
            out.append(("blank", ""))
        elif kind == "comment":
            out.append(("comment", draw(st_comment)))
        else:
            out.append(draw(st_entry_item()))
    return out


def _expected(items, source):
    """The entries that follow from the items -- line resp. place from 1,
    blanks and comments COUNTED."""
    return [
        (p[2], p[3], source, i + 1)
        for i, p in enumerate(items)
        if p[0] == "entry"
    ]


def _file_text(items, break_at_end, indent=""):
    lines = [
        (indent + p[1]) if p[0] == "comment" else p[1] for p in items
    ]
    text = "\n".join(lines)
    return text + "\n" if break_at_end else text


def _param_text(items, semicolon_at_end):
    text = ";".join(p[1] for p in items)
    return text + ";" if semicolon_at_end else text


# --- GL-5: format, broken input, union ----------------------------------------

@given(st_items(), st.booleans(), st.sampled_from(("", " ", "   ")))
def test_gl5_file_form_roundtrip(items, break_at_end, indent):
    text = _file_text(items, break_at_end, indent)
    actual = G.parse_file(text)
    assert isinstance(actual, list)
    assert [_tuple4(e) for e in actual] == _expected(items, "file")
    assert all(isinstance(e.variants, tuple) for e in actual)


@given(st_items(), st.booleans())
def test_gl5_parameter_form_roundtrip(items, semicolon_at_end):
    text = _param_text(items, semicolon_at_end)
    actual = G.parse_param(text)
    assert isinstance(actual, list)
    assert [_tuple4(e) for e in actual] == _expected(items, "request")
    assert all(isinstance(e.variants, tuple) for e in actual)


@given(st_items(), st.sampled_from(BROKEN), st.integers(min_value=0, max_value=6),
       st.booleans())
def test_gl5_broken_means_the_whole_input(items, broken, position, break_at_end):
    """Even if valid lines stand above it: no entry from them has effect."""
    position = min(position, len(items))
    combined = items[:position] + [("entry", broken, None, None)] + items[position:]
    with pytest.raises(G.GlossaryError):
        G.parse_file(_file_text(combined, break_at_end))
    with pytest.raises(G.GlossaryError):
        G.parse_param(_param_text(combined, break_at_end))


def test_gl5_broken_also_under_ten_good_lines():
    good = "\n".join(f"Name{i} = Variante{i}" for i in range(10))
    for broken in BROKEN:
        with pytest.raises(G.GlossaryError):
            G.parse_file(good + "\n" + broken + "\nNoch = einer\n")
        with pytest.raises(G.GlossaryError):
            G.parse_param(good.replace("\n", ";") + ";" + broken + ";Noch = einer")


def test_gl5_empty_input_is_valid_and_empty():
    assert G.parse_file("") == []
    assert G.parse_file("\n\n#nur Kommentar\n") == []
    assert G.parse_file("\n") == []
    assert G.parse_param("") == []
    assert G.parse_param(";;") == []
    assert G.parse_param("#nur Kommentar") == []


def test_gl5_example_file_and_parameter():
    """Same format in file and parameter."""
    text = ("Photosphäre\n# Kommentar\n"
            "Berly Digital = Berli Digital, Berly-Digital\n")
    assert [_tuple4(e) for e in G.parse_file(text)] == [
        ("Photosphäre", (), "file", 1),
        ("Berly Digital", ("Berli Digital", "Berly-Digital"), "file", 3),
    ]
    param = "Photosphäre;;Berly Digital = Berli Digital, Berly-Digital"
    assert [_tuple4(e) for e in G.parse_param(param)] == [
        ("Photosphäre", (), "request", 1),
        ("Berly Digital", ("Berli Digital", "Berly-Digital"), "request", 3),
    ]
    short = "Photosphäre;;Berly Digital = Berli Digital"
    assert [_tuple4(e) for e in G.parse_param(short)] == [
        ("Photosphäre", (), "request", 1),
        ("Berly Digital", ("Berli Digital",), "request", 3),
    ]


def test_gl5_second_equals_sign_belongs_to_the_variant():
    assert [_tuple4(e) for e in G.parse_file("a = b = c")] == [
        ("a", ("b = c",), "file", 1),
    ]


POOL = ("Berly", "berly.", "BERLY", "Berly Digital", "Berly-Digital",
        "berlydigital", "BD", "bd", "b.d.", "Photosphäre", "Server")


@st.composite
def st_merge_case(draw):
    out = {"request": [], "file": []}
    for source in ("request", "file"):
        for i in range(draw(st.integers(min_value=0, max_value=3))):
            out[source].append(Raw(
                draw(st.sampled_from(POOL)),
                tuple(draw(st.lists(st.sampled_from(POOL), max_size=2))),
                source,
                i + 1,
            ))
    return out["request"], out["file"]


@given(st_merge_case())
def test_gl5_merge_unions_and_warns(case):
    request, file = case
    merged = ref_merge(request, file)
    pairs, places = ref_conflicts(merged)
    assume(pairs == places)        # exactly ONE conflict place per pair
    with _log_records() as records:
        actual = G.merge([_entry(r) for r in request],
                         [_entry(r) for r in file])
    assert isinstance(actual, list)
    assert [_tuple4(e) for e in actual] == merged
    assert all(isinstance(e.variants, tuple) for e in actual)
    assert len(_by_level(records, logging.WARNING)) == pairs
    assert _by_level(records, logging.INFO) == []


def test_gl5_example_parameter_completes_the_file():
    """Spelling, source and line from the REQUEST, variants united, request
    first.

    DEVIATION FROM THE WORDING OF THE EXAMPLE, and why: the example expects
    variants=("Berli", "Berly-Digital"); "Berly-Digital" has, however, the
    same normal form as the united name "Berly Digital" ("berlydigital"),
    and GL-5 says "own name as variant out" -- exactly like the MEASURED
    counter case below (Entry(name="Berly", variants=("berly.",)) is quietly
    dropped because normalize("berly.") == "berly"). Both examples together
    are not satisfiable; the test follows the confirmed invariant and pins
    the deletion. What the example REALLY shows -- spelling, source and line
    from the request, variants united across the sources, request first --
    stands in the second part with a variant that has no normal form
    collision.
    """
    request = [_entry(Raw("Berly Digital", ("Berli",), "request", 1))]
    file = [_entry(Raw("berly digital", ("Berly-Digital",), "file", 7))]
    with _log_records() as records:
        actual = G.merge(request, file)
    assert [_tuple4(e) for e in actual] == [
        ("Berly Digital", ("Berli",), "request", 1),
    ]
    assert _by_level(records, logging.WARNING) == []
    file = [_entry(Raw("berly digital", ("Berli Digital", "Berli"), "file", 7))]
    with _log_records() as records:
        actual = G.merge(request, file)
    assert [_tuple4(e) for e in actual] == [
        ("Berly Digital", ("Berli", "Berli Digital"), "request", 1),
    ]
    assert _by_level(records, logging.WARNING) == []


def test_gl5_example_same_variant_under_two_names_warns_once():
    """BOTH entries remain, EXACTLY ONE warning per pair."""
    entries = [
        _entry(Raw("Berly", ("BD",), "file", 1)),
        _entry(Raw("Berly Digital", ("bd",), "file", 2)),
    ]
    with _log_records() as records:
        actual = G.merge([], entries)
    assert [_tuple4(e) for e in actual] == [
        ("Berly", ("BD",), "file", 1),
        ("Berly Digital", ("bd",), "file", 2),
    ]
    assert len(_by_level(records, logging.WARNING)) == 1


def test_gl5_example_variant_equal_to_name_of_another_entry():
    """GL-5, the SECOND warning case, MEASURED 2026-10-06."""
    request = [_entry(Raw("Berly", ("Berly Digital",), "request", 1))]
    file = [_entry(Raw("Berly-Digital", (), "file", 2))]
    with _log_records() as records:
        actual = G.merge(request, file)
    assert [_tuple4(e) for e in actual] == [
        ("Berly", ("Berly Digital",), "request", 1),
        ("Berly-Digital", (), "file", 2),
    ]
    assert len(_by_level(records, logging.WARNING)) == 1


def test_gl5_example_two_counter_cases_stay_silent():
    """A variant equal to the OWN name is quietly dropped; a variant that
    only UNSHARPLY equals another name is no warning -- only the normal form
    is compared."""
    own = [_entry(Raw("Berly", ("berly.",), "request", 1))]
    with _log_records() as records:
        assert [_tuple4(e) for e in G.merge(own, [])] == [
            ("Berly", (), "request", 1),
        ]
    assert _by_level(records, logging.WARNING) == []
    fuzzy = [
        _entry(Raw("Photosphäre", ("Fotosfähre",), "file", 1)),
        _entry(Raw("Fotosphaere", (), "file", 2)),
    ]
    with _log_records() as records:
        assert len(G.merge([], fuzzy)) == 2
    assert _by_level(records, logging.WARNING) == []


# --- Contract of Entry and GlossaryError --------------------------------------

def test_contract_entry_five_fields_without_default():
    """Since 2026-10-19: fifth field ``literal`` (name, *variants), no
    defaults, frozen and hashable as before."""
    fields = [f.name for f in dataclasses.fields(G.Entry)]
    assert fields == ["name", "variants", "source", "line", "literal"]
    for f in dataclasses.fields(G.Entry):
        assert f.default is dataclasses.MISSING
        assert f.default_factory is dataclasses.MISSING
    with pytest.raises(TypeError):
        G.Entry()
    with pytest.raises(TypeError):
        G.Entry(name="x")
    with pytest.raises(TypeError):
        G.Entry(name="x", variants=(), source="file", line=1)
    e = G.Entry(name="aiserver", variants=("Haiserver", "AI-Server"),
                source="request", line=1, literal=(True, False, True))
    assert e == G.Entry(name="aiserver", variants=("Haiserver", "AI-Server"),
                        source="request", line=1, literal=(True, False, True))
    assert e != G.Entry(name="aiserver", variants=("Haiserver", "AI-Server"),
                        source="request", line=1, literal=(False, False, True))
    assert e.literal == (True, False, True)
    assert len({e, e}) == 1                      # hashable
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.name = "x"
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.literal = (False, False, False)


def test_contract_glossary_error_is_value_error():
    assert issubclass(G.GlossaryError, ValueError)
    with pytest.raises(ValueError):
        G.parse_file("= a")


# --- GL-6: the file in service -------------------------------------------------

CONTENTS = (
    ("Photosphäre\n", [("Photosphäre", (), "file", 1)]),
    ("# Kommentar\nBerly Digital = Berli Digital, Berly-Digital\n",
     [("Berly Digital", ("Berli Digital", "Berly-Digital"), "file", 2)]),
    ("", []),
    ("A\nB = c\n\nD = e, f\n",
     [("A", (), "file", 1), ("B", ("c",), "file", 2),
      ("D", ("e", "f"), "file", 4)]),
)
BROKEN_CONTENTS = ("= a\n", "A = b\n= c\n", "--- = x\n")

MISSING = ("missing",)
_FILE_COUNTER = itertools.count()


class _Hook:
    """The two counted seams. They access the file THEMSELVES, without
    glossary -- this also verifies that no other path of the module touches
    the file system."""

    def __init__(self):
        self.stats = 0
        self.reads = 0

    def stat(self, path):
        self.stats += 1
        return os.stat(path)

    def read(self, path):
        self.reads += 1
        with open(path, "rb") as f:
            return f.read().decode("utf-8")


def _write(path, raw_bytes, time):
    path.write_bytes(raw_bytes)
    os.utime(path, ns=(time, time))


def _stamp(path):
    """The stamp, as the test sees it -- past the hooks. "Not present" is
    itself a stamp."""
    try:
        s = os.stat(path)
    except FileNotFoundError:
        return MISSING
    return (s.st_mtime_ns, s.st_size)


def _apply(path, kind, i, clock, state):
    if kind == "good":
        text, entries = CONTENTS[i % len(CONTENTS)]
        _write(path, text.encode("utf-8"), next(clock))
        return ("good", list(entries))
    if kind == "size":
        # A change that only changes the SIZE (same mtime_ns).
        text, entries = CONTENTS[i % len(CONTENTS)]
        time = path.stat().st_mtime_ns if path.exists() else next(clock)
        _write(path, text.encode("utf-8"), time)
        return ("good", list(entries))
    if kind == "broken":
        if state[0] == "broken":
            return state            # see module docstring (open question)
        text = BROKEN_CONTENTS[i % len(BROKEN_CONTENTS)]
        _write(path, text.encode("utf-8"), next(clock))
        return ("broken", [])
    if kind == "missing":
        path.unlink(missing_ok=True)
        return ("missing", [])
    raise AssertionError(kind)


@st.composite
def st_sequence(draw):
    start = draw(st.sampled_from(("good", "broken", "missing")))
    actions = []
    for _ in range(draw(st.integers(min_value=1, max_value=8))):
        actions.append((
            draw(st.sampled_from(
                ("read", "read", "read", "good", "size", "broken", "missing"))),
            draw(st.integers(min_value=0, max_value=3)),
        ))
    return (start, draw(st.integers(min_value=0, max_value=3))), actions


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st_sequence())
def test_gl6_state_sequence(tmp_path, sequence):
    """Every sequence of file states x every sequence of ``entries()`` calls.

    Counted: one ``_stat`` per call, one ``_read_text`` exactly when
    (mtime_ns, size) differs from the last ATTEMPT -- otherwise none, even
    if the last attempt was broken. Delivered is the last good version, and
    per state change after missing or broken comes EXACTLY ONE warning.
    """
    (start, start_i), actions = sequence
    path = tmp_path / f"glossar{next(_FILE_COUNTER)}.txt"
    clock = itertools.count(1_700_000_000_000_000_000, 10_000_000)
    state = _apply(path, start, start_i, clock, MISSING + ([],))
    hook = _Hook()
    with _patched(G, "_stat", hook.stat), \
            _patched(G, "_read_text", hook.read), \
            _log_records() as records:
        g = G.FileGlossary(path)
        assert hook.stats <= 1
        assert hook.reads <= 1
        phase = state[0]
        good = list(state[1]) if phase == "good" else []
        last = _stamp(path)
        assert len(_by_level(records, logging.WARNING)) == (0 if phase == "good" else 1)
        for kind, i in actions:
            if kind != "read":
                state = _apply(path, kind, i, clock, state)
                continue
            records.clear()
            pre_stats, pre_reads = hook.stats, hook.reads
            actual = g.entries()
            now = _stamp(path)
            assert hook.stats - pre_stats == 1
            fresh = now != last
            assert hook.reads - pre_reads == (1 if fresh and now != MISSING else 0)
            if fresh:
                previous, phase = phase, state[0]
                last = now
                if phase == "good":
                    good = list(state[1])
                warnings = 1 if phase != "good" and phase != previous else 0
            else:
                warnings = 0
            assert len(_by_level(records, logging.WARNING)) == warnings
            assert isinstance(actual, list)
            assert [_tuple4(e) for e in actual] == good
            assert _by_level(records, logging.INFO) == []


def test_gl6_without_change_no_second_read(tmp_path):
    """"two entries() calls without change make at most two os.stat and NO
    second read"."""
    path = tmp_path / "g.txt"
    _write(path, CONTENTS[0][0].encode("utf-8"), 1_700_000_000_000_000_000)
    hook = _Hook()
    with _patched(G, "_stat", hook.stat), \
            _patched(G, "_read_text", hook.read), \
            _log_records() as records:
        g = G.FileGlossary(path)
        assert hook.reads == 1
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[0][1]
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[0][1]
    assert hook.stats <= 3
    assert hook.reads == 1
    assert records == []


def test_gl6_new_timestamp_is_read(tmp_path):
    path = tmp_path / "g.txt"
    _write(path, CONTENTS[0][0].encode("utf-8"), 1_700_000_000_000_000_000)
    hook = _Hook()
    with _patched(G, "_stat", hook.stat), \
            _patched(G, "_read_text", hook.read), \
            _log_records():
        g = G.FileGlossary(path)
        _write(path, CONTENTS[3][0].encode("utf-8"), 1_700_000_000_010_000_000)
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[3][1]
    assert hook.reads == 2


def test_gl6_only_the_size_changed_is_read(tmp_path):
    """Same mtime_ns, different size."""
    path = tmp_path / "g.txt"
    time = 1_700_000_000_000_000_000
    _write(path, CONTENTS[0][0].encode("utf-8"), time)
    hook = _Hook()
    with _patched(G, "_stat", hook.stat), \
            _patched(G, "_read_text", hook.read), \
            _log_records():
        g = G.FileGlossary(path)
        _write(path, CONTENTS[1][0].encode("utf-8"), time)
        assert os.stat(path).st_mtime_ns == time
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[1][1]
    assert hook.reads == 2


def test_gl6_invisible_change_is_not_read(tmp_path):
    """Same mtime_ns AND same size: the stamp is the stamp, the content is
    not looked at."""
    path = tmp_path / "g.txt"
    time = 1_700_000_000_000_000_000
    _write(path, b"Photosphaere\n", time)
    hook = _Hook()
    with _patched(G, "_stat", hook.stat), \
            _patched(G, "_read_text", hook.read), \
            _log_records():
        g = G.FileGlossary(path)
        assert [_tuple4(e) for e in g.entries()] == [
            ("Photosphaere", (), "file", 1)]
        _write(path, b"Berlyserverx\n", time)
        assert os.stat(path).st_size == 13
        assert [_tuple4(e) for e in g.entries()] == [
            ("Photosphaere", (), "file", 1)]
    assert hook.reads == 1


def test_gl6_missing_file_warns_once_at_build(tmp_path):
    """"The file is missing (also at start): warning to the log, no
    replacement from the file"; if it becomes good later, the next call
    delivers its entries."""
    path = tmp_path / "fehlt.txt"
    hook = _Hook()
    with _patched(G, "_stat", hook.stat), \
            _patched(G, "_read_text", hook.read), \
            _log_records() as records:
        g = G.FileGlossary(path)
        assert len(_by_level(records, logging.WARNING)) == 1
        assert hook.reads == 0
        records.clear()
        assert g.entries() == []
        assert g.entries() == []
        assert records == []                      # no warning per request
        assert hook.reads == 0
        _write(path, CONTENTS[3][0].encode("utf-8"), 1_700_000_000_000_000_000)
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[3][1]
        assert _by_level(records, logging.WARNING) == []


def test_gl6_one_warning_per_state_change(tmp_path):
    """Good version A, then broken: warning ONCE, further calls deliver A
    still and do NOT warn again; if it becomes good again (content C), the
    next call delivers C."""
    path = tmp_path / "g.txt"
    clock = itertools.count(1_700_000_000_000_000_000, 10_000_000)
    _write(path, CONTENTS[0][0].encode("utf-8"), next(clock))
    hook = _Hook()
    with _patched(G, "_stat", hook.stat), \
            _patched(G, "_read_text", hook.read), \
            _log_records() as records:
        g = G.FileGlossary(path)
        assert records == []
        _write(path, BROKEN_CONTENTS[0].encode("utf-8"), next(clock))
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[0][1]
        assert len(_by_level(records, logging.WARNING)) == 1
        records.clear()
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[0][1]
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[0][1]
        assert records == []
        _write(path, CONTENTS[3][0].encode("utf-8"), next(clock))
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[3][1]
        assert records == []


def test_gl6_broken_utf8_keeps_the_last_good_version(tmp_path):
    path = tmp_path / "g.txt"
    clock = itertools.count(1_700_000_000_000_000_000, 10_000_000)
    _write(path, CONTENTS[0][0].encode("utf-8"), next(clock))
    hook = _Hook()
    with _patched(G, "_stat", hook.stat), \
            _patched(G, "_read_text", hook.read), \
            _log_records() as records:
        g = G.FileGlossary(path)
        _write(path, b"Berly\xff\xfe = x\n", next(clock))
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[0][1]
        assert len(_by_level(records, logging.WARNING)) == 1


def test_gl6_broken_at_build_and_good_later(tmp_path):
    path = tmp_path / "g.txt"
    clock = itertools.count(1_700_000_000_000_000_000, 10_000_000)
    _write(path, BROKEN_CONTENTS[2].encode("utf-8"), next(clock))
    hook = _Hook()
    with _patched(G, "_stat", hook.stat), \
            _patched(G, "_read_text", hook.read), \
            _log_records() as records:
        g = G.FileGlossary(path)
        assert len(_by_level(records, logging.WARNING)) == 1
        records.clear()
        assert g.entries() == []
        assert records == []
        _write(path, CONTENTS[0][0].encode("utf-8"), next(clock))
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[0][1]
        assert records == []


def test_contract_file_glossary_path(tmp_path):
    path = tmp_path / "g.txt"
    _write(path, CONTENTS[0][0].encode("utf-8"), 1_700_000_000_000_000_000)
    with _log_records():
        assert os.fspath(G.FileGlossary(path).path) == os.fspath(path)
        assert os.fspath(G.FileGlossary(str(path)).path) == str(path)


def test_gl6_the_content_comes_from_read_text(tmp_path):
    """``_read_text`` is the ONLY read access to the content: if the hook
    delivers something else, exactly its entries stand in the list."""
    path = tmp_path / "g.txt"
    clock = itertools.count(1_700_000_000_000_000_000, 10_000_000)
    _write(path, CONTENTS[0][0].encode("utf-8"), next(clock))
    with _patched(G, "_read_text", lambda p: CONTENTS[3][0]), _log_records():
        g = G.FileGlossary(path)
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[3][1]


def test_gl6_the_stamp_comes_from_stat(tmp_path):
    """``_stat`` is the ONLY stamp access: if its result stays the same, it
    is not re-read, even if the file really changed."""
    path = tmp_path / "g.txt"
    frozen = tmp_path / "gefroren.txt"
    clock = itertools.count(1_700_000_000_000_000_000, 10_000_000)
    _write(path, CONTENTS[0][0].encode("utf-8"), next(clock))
    _write(frozen, b"x", next(clock))
    hook = _Hook()
    with _patched(G, "_stat", lambda p: os.stat(frozen)), \
            _patched(G, "_read_text", hook.read), \
            _log_records():
        g = G.FileGlossary(path)
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[0][1]
        _write(path, CONTENTS[3][0].encode("utf-8"), next(clock))
        assert [_tuple4(e) for e in g.entries()] == CONTENTS[0][1]
    assert hook.reads == 1


def test_gl6_one_lock_keeps_check_load_and_switch_together(tmp_path):
    """Concurrent calls from multiple threads: while ONE caller hangs in the
    read, no second one returns, and nobody gets a half-read list. Events
    are observed, every wait has a time limit (testing.md, concurrency).
    """
    path = tmp_path / "g.txt"
    clock = itertools.count(1_700_000_000_000_000_000, 10_000_000)
    _write(path, CONTENTS[0][0].encode("utf-8"), next(clock))
    hook = _Hook()
    with _patched(G, "_stat", hook.stat), \
            _patched(G, "_read_text", hook.read), \
            _log_records():
        g = G.FileGlossary(path)
    _write(path, CONTENTS[3][0].encode("utf-8"), next(clock))

    inside = threading.Event()
    free = threading.Event()
    back = threading.Event()
    results = {}

    def slow(p):
        inside.set()
        assert free.wait(5.0), "the test never released the read"
        return hook.read(p)

    def call(i):
        results[i] = [_tuple4(e) for e in g.entries()]
        if i:
            back.set()

    with _patched(G, "_stat", hook.stat), \
            _patched(G, "_read_text", slow), _log_records():
        first = threading.Thread(target=call, args=(0,))
        first.start()
        assert inside.wait(5.0), "the first call never reached _read_text"
        rest = [threading.Thread(target=call, args=(i,)) for i in (1, 2, 3)]
        for thread in rest:
            thread.start()
        # While the first hangs in the read, no second may return:
        # checking, reloading and switching are under ONE lock.
        assert not back.wait(0.3)
        assert results == {}
        free.set()
        for thread in [first, *rest]:
            thread.join(5.0)
            assert not thread.is_alive(), "a call hangs"
    assert sorted(results) == [0, 1, 2, 3]
    for value in results.values():
        assert value == CONTENTS[3][1]
    assert hook.reads == 2


# =============================================================================
# The ``!`` marking per spelling (glossary.md, state 2026-10-19) -- GL-5
# with marking and GL-13. References written NEW from glossary.md, never
# from ``sttich``.
# =============================================================================

RawM = collections.namedtuple("RawM", "name variants source line literal")


def ref_verbatim(s):
    """glossary.md, "verbatim": lowercase, every whitespace run
    (``str.isspace()``) to exactly one space, whitespace at the edges out.
    Written character by character."""
    out = []
    pending_space = False
    for z in s.lower():
        if z.isspace():
            pending_space = True
            continue
        if pending_space and out:
            out.append(" ")
        pending_space = False
        out.append(z)
    return "".join(out)


def ref_merge_marked(request, file):
    """glossary.md, "union with marking", step by step.

    Groups by ``ref_normalize(name)`` (the marking of the name plays no
    role), request before file, each in line order. Per group: (1) pool of
    all spellings (per entry name, then variants) as (text, marked);
    (2) the same verbatim is ONE spelling -- text and place from the first
    occurrence, marked if any occurrence is marked; (3) name is the first,
    source and line from the first entry; (4) the rest in pool order, one
    UNMARKED falls out if the name is unmarked and has the same normal form
    or an earlier kept unmarked variant has the same normal form; a marked
    one never falls out."""
    ordered = (sorted(request, key=lambda e: e.line)
               + sorted(file, key=lambda e: e.line))
    groups = collections.OrderedDict()
    for e in ordered:
        groups.setdefault(ref_normalize(e.name), []).append(e)
    out = []
    for group in groups.values():
        combined = collections.OrderedDict()
        for e in group:
            for text, marked in zip((e.name, *e.variants), e.literal):
                verbatim = ref_verbatim(text)
                if verbatim in combined:
                    combined[verbatim][1] = combined[verbatim][1] or marked
                else:
                    combined[verbatim] = [text, marked]
        pieces = list(combined.values())
        name, name_marked = pieces[0]
        variants = []
        marking = [name_marked]
        unmarked = set()
        for text, marked in pieces[1:]:
            if not marked:
                nf = ref_normalize(text)
                if not name_marked and nf == ref_normalize(name):
                    continue
                if nf in unmarked:
                    continue
                unmarked.add(nf)
            variants.append(text)
            marking.append(marked)
        out.append((name, tuple(variants), group[0].source, group[0].line,
                    tuple(marking)))
    return out


def _entry_m(raw):
    return G.Entry(
        name=raw.name,
        variants=tuple(raw.variants),
        source=raw.source,
        line=raw.line,
        literal=tuple(raw.literal),
    )


def _tuple5(entry):
    return (entry.name, entry.variants, entry.source, entry.line,
            entry.literal)


def _spellings(e):
    return list(zip((e.name, *e.variants), e.literal))


# --- Generators with marking ----------------------------------------------------

# The text behind the ``!``: not empty, without edge whitespace; it MAY start
# with ``!`` (``!!abc`` is the marked ``!abc``) or ``#`` (``!#abc`` is no
# comment). A marked NAME needs a non-empty normal form.
st_marked_name = st.text(alphabet=FIELD, min_size=1, max_size=9).filter(
    lambda s: s == s.strip() and ref_normalize(s) != "")
st_marked_variant = st.text(alphabet=FIELD + "=", min_size=1, max_size=9).filter(
    lambda s: s == s.strip())
AFTER_EXCLAMATION = ("", " ", "  ", "\t")
BROKEN_MARKED = ("!", "! ", "= !", "a = b, !", "!= x", "!---", "X = !",
                 "a = !  , b", "!\t= x", "!!", "!#", "  !  ")


@st.composite
def st_entry_item_marked(draw):
    """An entry line in which every spelling perhaps carries a ``!`` with or
    without whitespace behind it -- plus the entry that MUST come out (text
    without ``!``, ``literal`` per spelling)."""
    def spelling(marked_st, unmarked_st):
        if draw(st.booleans()):
            text = draw(marked_st)
            return "!" + draw(st.sampled_from(AFTER_EXCLAMATION)) + text, text, True
        text = draw(unmarked_st)
        return text, text, False

    raw_name, name, name_marked = spelling(st_marked_name, st_name_field)
    parts = [draw(st.sampled_from(PADDING)), raw_name,
             draw(st.sampled_from(PADDING))]
    variants = []
    literal = [name_marked]
    for i in range(draw(st.integers(min_value=0, max_value=3))):
        raw_v, v, marked = spelling(st_marked_variant, st_variant_field)
        parts.append("=" if i == 0 else ",")
        parts.append(draw(st.sampled_from(PADDING)))
        parts.append(raw_v)
        parts.append(draw(st.sampled_from(PADDING)))
        variants.append(v)
        literal.append(marked)
    return ("entry", "".join(parts), name, tuple(variants), tuple(literal))


@st.composite
def st_items_marked(draw, max_items=5):
    out = []
    for _ in range(draw(st.integers(min_value=0, max_value=max_items))):
        kind = draw(st.sampled_from(("blank", "comment", "entry", "entry")))
        if kind == "blank":
            out.append(("blank", ""))
        elif kind == "comment":
            out.append(("comment", draw(st_comment)))
        else:
            out.append(draw(st_entry_item_marked()))
    return out


def _expected_m(items, source):
    return [
        (p[2], p[3], source, i + 1, p[4])
        for i, p in enumerate(items)
        if p[0] == "entry"
    ]


# --- GL-5: format with marking ---------------------------------------------------

@given(st_items_marked(), st.booleans(), st.sampled_from(("", " ", "   ")))
def test_gl5_file_form_roundtrip_with_marking(items, break_at_end, indent):
    actual = G.parse_file(_file_text(items, break_at_end, indent))
    assert [_tuple5(e) for e in actual] == _expected_m(items, "file")
    for e in actual:
        assert isinstance(e.literal, tuple)
        assert all(isinstance(m, bool) for m in e.literal)


@given(st_items_marked(), st.booleans())
def test_gl5_parameter_form_roundtrip_with_marking(items, semicolon_at_end):
    actual = G.parse_param(_param_text(items, semicolon_at_end))
    assert [_tuple5(e) for e in actual] == _expected_m(items, "request")
    for e in actual:
        assert isinstance(e.literal, tuple)
        assert all(isinstance(m, bool) for m in e.literal)


@given(st_items_marked(), st.sampled_from(BROKEN_MARKED),
       st.integers(min_value=0, max_value=6), st.booleans())
def test_gl5_empty_after_the_exclamation_mark_is_broken(items, broken, position,
                                                        break_at_end):
    """A spelling empty after the ``!`` (and a marked name with an empty
    normal form) raises for the WHOLE input, at every position."""
    position = min(position, len(items))
    combined = items[:position] + [("entry", broken, None, None, None)] + items[position:]
    with pytest.raises(G.GlossaryError):
        G.parse_file(_file_text(combined, break_at_end))
    with pytest.raises(G.GlossaryError):
        G.parse_param(_param_text(combined, break_at_end))


def test_gl5_broken_after_the_exclamation_mark_the_examples():
    """Examples, "broken": each alone, under good lines, in both forms."""
    good = "\n".join(f"Name{i} = Variante{i}, !Wort{i}" for i in range(10))
    for broken in ("!", "! ", "= !", "a = b, !", "!= x", "!---", "X = !"):
        with pytest.raises(G.GlossaryError):
            G.parse_param(broken)
        with pytest.raises(G.GlossaryError):
            G.parse_file(broken + "\n")
        with pytest.raises(G.GlossaryError):
            G.parse_file(good + "\n" + broken + "\nNoch = einer\n")
        with pytest.raises(G.GlossaryError):
            G.parse_param(good.replace("\n", ";") + ";" + broken + ";Noch = einer")
    with pytest.raises(G.GlossaryError):
        G.parse_file("Berly\nX = !\n")


def _p(text, source="request"):
    entries = (G.parse_param(text) if source == "request"
               else G.parse_file(text))
    return [_tuple5(e) for e in entries]


def test_gl5_format_examples_with_exclamation_mark():
    """Examples, "format", and the worked example."""
    human = "!aiserver = Haiserver, !AI-Server"
    assert _p(human) == [
        ("aiserver", ("Haiserver", "AI-Server"), "request", 1, (True, False, True))]
    assert _p("# x\n" + human + "\n", "file") == [
        ("aiserver", ("Haiserver", "AI-Server"), "file", 2, (True, False, True))]
    assert _p("! AI-Server") == _p("!AI-Server") == [
        ("AI-Server", (), "request", 1, (True,))]
    assert _p("Ber!ky = Berly!") == [
        ("Ber!ky", ("Berly!",), "request", 1, (False, False))]
    assert _p("!!abc") == [("!abc", (), "request", 1, (True,))]
    assert _p("!#abc") == [("#abc", (), "request", 1, (True,))]
    assert _p("#abc\n!#abc\n", "file") == [("#abc", (), "file", 2, (True,))]
    assert _p("!Berly.") == [("Berly.", (), "request", 1, (True,))]
    assert _p("X = ...") == [("X", ("...",), "request", 1, (False, False))]
    assert _p("!abc = x, !y") == [("abc", ("x", "y"), "request", 1, (True, False, True))]
    assert _p("  !  AI-Server  =  ! Haiserver ,Aiserver ;; Berly = !berly") == [
        ("AI-Server", ("Haiserver", "Aiserver"), "request", 1, (True, True, False)),
        ("Berly", ("berly",), "request", 3, (False, True)),
    ]


# --- GL-5: union with marking ----------------------------------------------------

POOL_M = ("Berly", "berly", "BERLY", "berly.", "Berly Digital", "Berly-Digital",
          "berly  digital", "berlydigital", "BD", "bd", "b.d.", "aiserver",
          "AI-Server", "AI Server", "ai  server", "AISERVER", "Haiserver",
          "Photosphäre")


@st.composite
def st_merge_case_marked(draw):
    out = {"request": [], "file": []}
    for source in ("request", "file"):
        for i in range(draw(st.integers(min_value=0, max_value=3))):
            variants = tuple(draw(st.lists(st.sampled_from(POOL_M), max_size=2)))
            out[source].append(RawM(
                draw(st.sampled_from(POOL_M)),
                variants,
                source,
                i + 1,
                tuple(draw(st.booleans()) for _ in range(1 + len(variants))),
            ))
    return out["request"], out["file"]


@given(st_merge_case_marked())
def test_gl5_merge_with_marking_against_the_reference(case):
    request, file = case
    merged = ref_merge_marked(request, file)
    pairs, places = ref_conflicts(merged)
    assume(pairs == places)        # exactly ONE conflict place per pair
    with _log_records() as records:
        actual = G.merge([_entry_m(r) for r in request],
                         [_entry_m(r) for r in file])
    assert isinstance(actual, list)
    assert [_tuple5(e) for e in actual] == merged
    assert len(_by_level(records, logging.WARNING)) == pairs
    assert _by_level(records, logging.INFO) == []


@given(st_merge_case_marked())
def test_gl5_merge_loses_no_marking_and_no_anchor(case):
    """State predicate: every marked verbatim of the input stands marked in
    the entry of its group; every unmarked spelling stands there as unmarked
    with its normal form or has merged into a marked one with its verbatim."""
    request, file = case
    with _log_records():
        actual = G.merge([_entry_m(r) for r in request],
                         [_entry_m(r) for r in file])
    for e in actual:
        assert isinstance(e.literal, tuple)
        assert len(e.literal) == 1 + len(e.variants)
        assert all(isinstance(m, bool) for m in e.literal)
    group = {ref_normalize(e.name): e for e in actual}
    assert len(group) == len(actual)                  # different names separate
    for raw in (*request, *file):
        e = group[ref_normalize(raw.name)]
        for s, marked in _spellings(raw):
            if marked:
                assert (ref_verbatim(s), True) in [
                    (ref_verbatim(t), m) for t, m in _spellings(e)]
            else:
                assert any(
                    (not m and ref_normalize(t) == ref_normalize(s))
                    or (m and ref_verbatim(t) == ref_verbatim(s))
                    for t, m in _spellings(e)
                )


@pytest.mark.parametrize("request_text, file_text, expected", [
    ("!aiserver", "aiserver = Haiserver",
     [("aiserver", ("Haiserver",), "request", 1, (True, False))]),
    ("aiserver", "!AI-Server = Haiserver",
     [("aiserver", ("AI-Server", "Haiserver"), "request", 1, (False, True, False))]),
    ("!AI-Server", "aiserver = Haiserver",
     [("AI-Server", ("aiserver", "Haiserver"), "request", 1, (True, False, False))]),
    ("", "Berly = Berli, !berly",
     [("Berly", ("Berli",), "file", 1, (True, False))]),
    ("Berly = Berli, !berly", "",
     [("Berly", ("Berli",), "request", 1, (True, False))]),
])
def test_gl5_union_with_marking_the_domain_examples(request_text, file_text, expected):
    with _log_records() as records:
        actual = G.merge(G.parse_param(request_text), G.parse_file(file_text))
    assert [_tuple5(e) for e in actual] == expected
    assert _by_level(records, logging.WARNING) == []


def test_gl5_warning_unchanged_by_normal_form_marked_counted():
    """``!AI-Server`` and ``!AI Server`` under two names: same normal form,
    different verbatim -- both remain, EXACTLY ONE warning (price,
    deliberate, glossary.md)."""
    with _log_records() as records:
        actual = G.merge(G.parse_param("Alpha = !AI-Server; Beta = !AI Server"), [])
    assert [_tuple5(e) for e in actual] == [
        ("Alpha", ("AI-Server",), "request", 1, (False, True)),
        ("Beta", ("AI Server",), "request", 2, (False, True)),
    ]
    assert len(_by_level(records, logging.WARNING)) == 1


# --- GL-13: without marking byte for byte as before ------------------------------

@given(st_items(), st.booleans(), st.sampled_from(("", " ", "   ")))
def test_gl13_without_exclamation_mark_parse_as_before_and_literal_false(
        items, break_at_end, indent):
    """The previous generators (without a leading ``!``, a ``!`` in the
    middle of a field or at the end is text): the same four fields as before,
    and ``literal`` ``False`` everywhere."""
    for actual, source in (
            (G.parse_file(_file_text(items, break_at_end, indent)), "file"),
            (G.parse_param(_param_text(items, break_at_end)), "request")):
        assert [_tuple5(e) for e in actual] == [
            (*t, (False,) * (1 + len(t[1]))) for t in _expected(items, source)
        ]


@given(st_merge_case())
def test_gl13_merge_without_marking_as_before(case):
    """The previous union (the ``ref_merge`` above) with the number of
    warnings, and ``literal`` in the result ``False`` everywhere."""
    request, file = case
    merged = ref_merge(request, file)
    pairs, places = ref_conflicts(merged)
    assume(pairs == places)
    with _log_records() as records:
        actual = G.merge([_entry(r) for r in request],
                         [_entry(r) for r in file])
    assert [_tuple5(e) for e in actual] == [
        (*t, (False,) * (1 + len(t[1]))) for t in merged
    ]
    assert len(_by_level(records, logging.WARNING)) == pairs


def test_gl13_exclamation_mark_in_the_middle_and_at_the_end_is_text():
    """The same input with and without a ``!`` in the middle of or at the
    end of a spelling: only the text differs, never the marking."""
    assert _p("Berly = Berli") == [("Berly", ("Berli",), "request", 1, (False, False))]
    assert _p("Ber!ky = Berli!") == [
        ("Ber!ky", ("Berli!",), "request", 1, (False, False))]
    assert _p("Berly!\nBe!rki = x!y\n", "file") == [
        ("Berly!", (), "file", 1, (False,)),
        ("Be!rki", ("x!y",), "file", 2, (False, False)),
    ]
