# why: GL-16, GL-17, contract G.entry_line, contract G.Addition,
#       contract G.Collision, contract G.add_entry
"""File-writing: ``line`` and ``supplement`` (glossary.md,
section "Writing the file", as of 2026-11-15).

GL-16  ``line(e)`` renders an Entry character by character per glossary.md;
       ``parse_param(line(e))`` and ``parse_file(line(e) + "\\n")`` yield
       ``[e]`` except for ``source`` and ``line``; without marking no new
       ``!``, all marked differs by exactly the ``!`` characters.
GL-17  ``supplement(text, new)``: broken text raises ``GlossaryError`` (not
       ``Collision``); a NEW normal form of ``new`` that shares a spelling
       of ANOTHER entry raises ``Collision``; otherwise exactly the line of
       ``E`` replaced by ``line(R)`` or ``line(R)`` appended, every other
       line byte for byte, idempotent, and ``replace`` over the result hits
       every spelling of ``new`` as ``R.name``.

ORACLE: ``ref_line`` and ``ref_supplement`` are written fresh from glossary.md
and never import ``G.entry_line`` or ``G.add_entry``. ``parse_file``,
``parse_param`` and ``merge`` are allowed oracles because GL-17 defines the
contract of ``supplement`` literally over them (docs/architecture/testing.md,
"same function"); their correctness is carried by GL-1 to GL-15.
``ref_normalize`` and ``ref_wording`` are written fresh here from the
character rule. The examples serve as fixed starting cases (``@example``)
with explicit expectations in the property tests (testing.md: alongside the
differential, at least one explicit expectation as anchor).

REGION, deliberately restricted, and WHY:
* No spelling starts with ``!`` as TEXT (``!!abc``): GL-16 excludes the
  leading ``!``, and GL-17 does not need it.
* No name starts with ``#`` (that would be a comment line), no name carries
  ``=``; variants may carry ``=`` and a leading ``#`` (glossary.md: a second
  ``=`` belongs to the variant) -- but only in GL-17, GL-16 excludes both.
* Blank lines are ``""`` (with ``\\r`` in a ``\\r\\n`` line), never just
  whitespace: glossary.md leaves this open.
* The ``replace`` guarantee from GL-17 is only checked for spellings ``s``
  without sentence or separator characters at the edges (as stated in GL-17),
  only for ``s`` that R has as an anchor (same wording as a spelling of R;
  an unmarked spelling that fell out of R, like ``K I Server`` under
  ``aiserver``, is no anchor and may fail at the window boundary n+1),
  and only
  if no OTHER entry of the new text can beat ``s`` before ``R`` by the
  match rules ("as far as the match rules of this domain allow for R",
  glossary.md): a spelling with normal form ``normalize(s)`` in an EARLIER
  line (exact, same length, earlier line wins) or an unmarked one with a
  normal form one character longer from ``FUZZY_MIN_CHARS`` (fuzzy, longer
  anchor wins).
"""

import builtins
import contextlib
import dataclasses
import inspect
import logging
import os
import unicodedata
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from sttich import glossary as G

LOGGER = "sttich.glossary"


# --- Reference from glossary.md, written fresh here --------------------------

def ref_normalize(s):
    """glossary.md, "Normal form": lowercase, without characters of
    categories P and Z and without whitespace."""
    return "".join(
        z for z in s.lower()
        if unicodedata.category(z)[0] not in "PZ" and not z.isspace()
    )


def ref_wording(s):
    """glossary.md, "Wording": lowercase, each whitespace run one space,
    edges without whitespace."""
    return " ".join(s.lower().split())


def ref_line(e):
    """glossary.md, ``line``: ``!`` before the name if ``literal[0]``, the
    name separated from variants by `` = ``, variants separated by ``, ``,
    each with ``!`` before if marked."""
    parts = []
    for text, marked in zip((e.name, *e.variants), e.literal):
        parts.append(("!" if marked else "") + text)
    out = parts[0]
    if len(parts) > 1:
        out += " = " + ", ".join(parts[1:])
    return out


def _spellings(e):
    return (e.name, *e.variants)


def ref_supplement(text, new):
    """glossary.md, "Writing the file", steps 1 to 6, over the line list
    ``text.split("\\n")``.

    Returns: ``("kollision", [(spelling_new, O, spelling_O), ...])``
    or ``("ok", text, line, number, changed, R, E)``.
    """
    old = G.parse_file(text)                       # 1. errors pass through
    key = ref_normalize(new.name)
    old_entry = next((e for e in old if ref_normalize(e.name) == key), None)
    new_forms = {ref_normalize(s) for s in _spellings(new)}  # 3. collision
    if old_entry is not None:
        new_forms -= {ref_normalize(s) for s in _spellings(old_entry)}
    positions = []
    for other in old:
        if ref_normalize(other.name) == key:
            continue
        for s_o in _spellings(other):
            for s_n in _spellings(new):
                nf = ref_normalize(s_n)
                if nf in new_forms and nf == ref_normalize(s_o):
                    positions.append((s_n, other, s_o))
    if positions:
        return ("kollision", positions)
    if old_entry is not None:                                # 4. and 5.
        new_d = dataclasses.replace(new, source="file", line=old_entry.line + 1)
        merged = G.merge([], [old_entry, new_d])
        assert len(merged) == 1, merged
        r = merged[0]
        z = ref_line(r)
        if r == old_entry:
            return ("ok", text, z, old_entry.line, False, r, old_entry)
        lines = text.split("\n")
        before = lines[old_entry.line - 1]
        lines[old_entry.line - 1] = z + ("\r" if before.endswith("\r") else "")
        return ("ok", "\n".join(lines), z, old_entry.line, True, r, old_entry)
    new_d = dataclasses.replace(new, source="file", line=1)  # 4. and 6.
    merged = G.merge([], [new_d])
    assert len(merged) == 1, merged
    r = merged[0]
    z = ref_line(r)
    base = text if (text == "" or text.endswith("\n")) else text + "\n"
    return ("ok", base + z + "\n", z, base.count("\n") + 1, True, r, None)


# --- Observer: no log, no file ------------------------------------------------

class _Collector(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append((record.levelname, record.getMessage()))


@contextlib.contextmanager
def _still():
    """Log handler on logger ``sttich.glossar`` (all levels) and
    ``open``/``os.open`` as "raises" -- neither ``line`` nor ``supplement``
    opens a file or writes a log line."""
    log = logging.getLogger(LOGGER)
    collector = _Collector()
    old_level = log.level
    log.addHandler(collector)
    log.setLevel(logging.DEBUG)

    def _forbidden(*args, **kwargs):
        raise AssertionError(("FileAccess", args))

    try:
        with mock.patch.object(builtins, "open", _forbidden), \
                mock.patch.object(os, "open", _forbidden):
            yield collector
    finally:
        log.removeHandler(collector)
        log.setLevel(old_level)


# --- Generators ---------------------------------------------------------------

TEXT = "abeikprstuyäöüßKBP019 -.()!#"
POOL = (
    "aiserver", "AI-Server", "AI Server", "Haiserver", "Eaiserver",
    "Parakeet", "Parakit", "Berly", "Berli", "Berly.", "Ber!ky", "Berly!",
    "Berly-Server", "Jörg Müß-1", "Jorg Muss 1", "Photosphäre", "Fotosfähre",
)
POOL_VARIANTE = POOL + ("#x", "y=z", "...", "a=")
FORMEN = (lambda s: s, str.lower, str.upper, str.swapcase,
          lambda s: s.replace("-", " "), lambda s: s.replace(" ", "-"))


def _clean(s):
    return (s == s.strip() and s != "" and not s.startswith("!")
            and not any(z in s for z in ",;\n\r"))


def _suitable_name(s):
    return (_clean(s) and "=" not in s and not s.startswith("#")
            and ref_normalize(s) != "")


@st.composite
def st_form(draw, source):
    return draw(st.sampled_from(FORMEN))(draw(source))


st_name_free = st.one_of(
    st_form(st.sampled_from(POOL)),
    st.text(alphabet=TEXT, min_size=1, max_size=10),
).map(str.strip).filter(_suitable_name)

st_variant_free = st.one_of(
    st_form(st.sampled_from(POOL_VARIANTE)),
    st.text(alphabet=TEXT + "=", min_size=1, max_size=10),
).map(str.strip).filter(_clean)

# GL-16: Name and variants without leading !, without =, without ,, without ;,
# without # at start, not empty; the name with non-empty normal form.
st_variant_16 = st_variant_free.filter(
    lambda s: "=" not in s and not s.startswith("#"))


@st.composite
def st_entry_16(draw):
    name = draw(st_name_free)
    variants = tuple(draw(st.lists(st_variant_16, max_size=4)))
    literal = tuple(draw(st.lists(st.booleans(), min_size=1 + len(variants),
                                  max_size=1 + len(variants))))
    source = draw(st.sampled_from(("request", "file")))
    line_num = draw(st.integers(min_value=1, max_value=40))
    return G.Entry(name=name, variants=variants, source=source,
                         line=line_num, literal=literal)


st_edge = st.sampled_from(("", "", " ", "  ", "\t"))


@st.composite
def st_line_form(draw, name, variants, marked):
    """File or parameter form of a SINGLE entry with arbitrary whitespace
    around ``=`` and ``,``, at the edges and after the ``!``."""
    def piece(text, m):
        return ("!" + draw(st.sampled_from(("", " "))) if m else "") + text

    parts = [draw(st_edge) + piece(name, marked[0])]
    if variants:
        right = []
        for text, m in zip(variants, marked[1:]):
            right.append(draw(st_edge) + piece(text, m) + draw(st_edge))
        parts.append(draw(st_edge) + "=" + ",".join(right))
    return "".join(parts) + draw(st_edge)


@st.composite
def st_entry_raw(draw, name=None, out=()):
    """(name, variants, marked) -- variants also from ``out`` (spellings of
    the file, so E-matches, mark-OR and collisions occur often)."""
    if name is None:
        name = draw(st_name_free)
    sources = [st_variant_free]
    if out:
        sources.append(st_form(st.sampled_from(out)).filter(_clean))
    variants = draw(st.lists(st.one_of(*sources), max_size=3))
    marked = draw(st.lists(st.booleans(), min_size=1 + len(variants),
                           max_size=1 + len(variants)))
    return name, variants, marked


@st.composite
def st_file(draw):
    """glossary.txt-like file: entries, ``#`` headings (also with leading
    whitespace), blank lines; each line with ``\\r`` or not; with and without
    ``\\n`` at end; also empty. Returns (text, raw_entries)."""
    lines = []
    raw = []
    for _ in range(draw(st.integers(min_value=0, max_value=8))):
        kind = draw(st.sampled_from(("entry", "entry", "entry",
                                     "kommentar", "leer", "doppelt")))
        if kind == "doppelt" and raw:
            # second line with same name normal form behind an earlier one
            name = draw(st_form(st.sampled_from([r[0] for r in raw])))
            name = name if _suitable_name(name) else raw[0][0]
            entry = draw(st_entry_raw(name=name))
        elif kind in ("entry", "doppelt"):
            entry = draw(st_entry_raw(
                out=tuple(s for r in raw for s in (r[0], *r[1]))))
        elif kind == "kommentar":
            lines.append(draw(st_edge) + "#"
                          + draw(st.text(alphabet=TEXT + "=,;", max_size=8)))
            continue
        else:
            lines.append("")
            continue
        raw.append(entry)
        lines.append(draw(st_line_form(*entry)))
    lines = [z + ("\r" if draw(st.booleans()) else "") for z in lines]
    text = "\n".join(lines)
    if lines and draw(st.booleans()):
        text += "\n"
    return text, raw


@st.composite
def st_case_17(draw):
    """(text, raw_new, None): new often carries the name of a file entry in
    different case or hyphen form, variants often from the file's spellings
    (E: mark-OR, own names; others: collision)."""
    text, raw = draw(st_file())
    all_spellings = tuple(s for r in raw for s in (r[0], *r[1]))
    name = None
    if raw and draw(st.booleans()):
        name = draw(st_form(st.sampled_from([r[0] for r in raw])))
        if not _suitable_name(name):
            name = None
    entry = draw(st_entry_raw(name=name, out=all_spellings))
    return text, draw(st_line_form(*entry)), None


def _addition(text, line, number, changed):
    return G.Addition(text=text, line=line, number=number,
                      changed=changed)


def _edge_is_char(s):
    def is_char(z):
        return z.isspace() or unicodedata.category(z)[0] in "PZ"
    return is_char(s[0]) or is_char(s[-1])


# --- GL-16: line --------------------------------------------------------------

def _e(name, *variants, literal, source="request", line=1):
    return G.Entry(name=name, variants=tuple(variants), source=source,
                         line=line, literal=tuple(literal))


@given(e=st_entry_16(), expected=st.none())
@example(e=_e("aiserver", "Haiserver", "AI-Server",
              literal=(True, False, True)),
         expected="!aiserver = Haiserver, !AI-Server")
@example(e=_e("Parakeet", literal=(False,), source="file", line=7),
         expected="Parakeet")
@example(e=_e("Parakeet", literal=(True,)), expected="!Parakeet")
@example(e=_e("Ber!ky", "Berly!", "Berly.", literal=(False, True, False)),
         expected="Ber!ky = !Berly!, Berly.")
@example(e=_e("Jörg Müß-1", "Jorg Muss 1", literal=(False, False)),
         expected="Jörg Müß-1 = Jorg Muss 1")
@example(e=_e("Berly", "Berli", "Berli", "berly", literal=(True, True, True, True)),
         expected="!Berly = !Berli, !Berli, !berly")
def test_line_gl16(e, expected):
    with _still() as collector:
        z = G.entry_line(e)
    assert collector.lines == []
    assert isinstance(z, str)
    assert z == ref_line(e)
    if expected is not None:
        assert z == expected
    assert "\n" not in z and "\r" not in z
    assert z == z.strip()
    assert z.startswith("!") == e.literal[0]
    assert (" = " in z) == bool(e.variants)
    # Roundtrip over both forms, except source and line
    assert G.parse_param(z) == [
        dataclasses.replace(e, source="request", line=1)]
    assert G.parse_file(z + "\n") == [
        dataclasses.replace(e, source="file", line=1)]
    # metamorphic: without marking no new !, all marked exactly by the !
    without = dataclasses.replace(e, literal=(False,) * len(e.literal))
    with_ = dataclasses.replace(e, literal=(True,) * len(e.literal))
    z_without = G.entry_line(without)
    z_with = G.entry_line(with_)
    assert z_without.count("!") == sum(s.count("!") for s in _spellings(e))
    assert z_with == "!" + z_without.replace(" = ", " = !").replace(", ", ", !")
    assert len(z_with) - len(z_without) == len(e.literal)


# --- GL-17: supplement --------------------------------------------------------

T_TECHNIK = "# Technik\naiserver =Haiserver\n\n# Projekte\nParakeet\n"


@given(case=st_case_17())
# glossary.md step 4: file name stays, marked name of the request becomes
# marked variant, E first in pool
@example(case=(T_TECHNIK, "!AI-Server = Eaiserver", (
    "# Technik\naiserver = Haiserver, !AI-Server, Eaiserver\n\n# Projekte\nParakeet\n",
    "aiserver = Haiserver, !AI-Server, Eaiserver", 2, True)))
@example(case=("# Technik\naiserver = Haiserver, !AI-Server, Eaiserver\n",
               "!AI-Server = Eaiserver", (
                   "# Technik\naiserver = Haiserver, !AI-Server, Eaiserver\n",
                   "aiserver = Haiserver, !AI-Server, Eaiserver", 2, False)))
# Step 4: the variant equal to the own name silently drops (E last line)
@example(case=(T_TECHNIK, "parakeet = Parakit, Parakeet", (
    "# Technik\naiserver =Haiserver\n\n# Projekte\nParakeet = Parakit\n",
    "Parakeet = Parakit", 5, True)))
# Step 4 and 6 without E: appended as new last line
@example(case=(T_TECHNIK, "Berly = berly, Berli", (
    T_TECHNIK + "Berly = Berli\n", "Berly = Berli", 6, True)))
# Step 5: R == E, text stays, line canonical despite different whitespace
@example(case=(T_TECHNIK, "Aiserver = haiserver", (
    T_TECHNIK, "aiserver = Haiserver", 2, False)))
# Step 5: marking by OR onto the line, name and variant
@example(case=(T_TECHNIK, "!aiserver", (
    T_TECHNIK.replace("aiserver =Haiserver", "!aiserver = Haiserver"),
    "!aiserver = Haiserver", 2, True)))
@example(case=(T_TECHNIK, "aiserver = !Haiserver", (
    T_TECHNIK.replace("aiserver =Haiserver", "aiserver = !Haiserver"),
    "aiserver = !Haiserver", 2, True)))
# Step 5: a \r at line end stays behind
@example(case=("# x\r\naiserver = Haiserver\r\nParakeet\r\n", "aiserver = Eaiserver", (
    "# x\r\naiserver = Haiserver, Eaiserver\r\nParakeet\r\n",
    "aiserver = Haiserver, Eaiserver", 2, True)))
# Step 6: without \n at end add one first; empty text; only comment
@example(case=("Parakeet", "Berly = berly, Berli", (
    "Parakeet\nBerly = Berli\n", "Berly = Berli", 2, True)))
@example(case=("", "Berly = berly, Berli", (
    "Berly = Berli\n", "Berly = Berli", 1, True)))
@example(case=("# x\r\nParakeet\r\n", "Berly", (
    "# x\r\nParakeet\r\nBerly\n", "Berly", 3, True)))
@example(case=("# nur Kommentar\n\n", "Berly", (
    "# nur Kommentar\n\nBerly\n", "Berly", 3, True)))
# Step 3: second line with same name normal form behind E does not count as
# another entry, the earlier one applies
@example(case=("aiserver = Haiserver\nAISERVER = Haiser\n", "aiserver = Eaiserver", (
    "aiserver = Haiserver, Eaiserver\nAISERVER = Haiser\n",
    "aiserver = Haiserver, Eaiserver", 1, True)))
@example(case=("aiserver = Haiserver\nAISERVER = Haiser\n", "aiserver = Haiser", (
    "aiserver = Haiserver, Haiser\nAISERVER = Haiser\n",
    "aiserver = Haiserver, Haiser", 1, True)))
# Step 3: existing collisions (E vs others, others among themselves) do not
# block
@example(case=("aiserver = Haiserver\nHaiserver\n", "aiserver = Eaiserver", (
    "aiserver = Haiserver, Eaiserver\nHaiserver\n",
    "aiserver = Haiserver, Eaiserver", 1, True)))
@example(case=("Berly = Berli\nBerli\nParakeet\n", "Parakeet = Parakit", (
    "Berly = Berli\nBerli\nParakeet = Parakit\n", "Parakeet = Parakit", 3, True)))
# Step 3: collision via variant or name of another entry, as name and as
# variant of new: (spelling, other name, its line)
@example(case=("# Personen\nBerly = Berli\n", "Berli", ("Berli", "Berly", 2)))
@example(case=("# x\nParakeet\naiserver = Haiserver\n",
               "aiserver = Parakit, Parakeet", ("Parakeet", "Parakeet", 2)))
@example(case=("# x\n\nBerly = Berli\naiserver\n", "aiserver = Berli",
               ("Berli", "Berly", 3)))
def test_supplement_gl17(case):
    text, raw, expected = case
    entries = G.parse_param(raw)
    assert len(entries) == 1, (raw, entries)
    new = entries[0]
    expected_result = ref_supplement(text, new)

    if expected_result[0] == "kollision":
        with _still() as collector, pytest.raises(G.Collision) as info:
            G.add_entry(text, new)
        assert collector.lines == []
        assert isinstance(info.value, G.GlossaryError)
        message = str(info.value)
        assert any(
            other.name in message and str(other.line) in message
            and (s_n in message or s_o in message)
            for s_n, other, s_o in expected_result[1]
        ), (message, expected_result[1])
        if expected is not None:
            assert len(expected) == 3, ("collision expected", expected)
            for part in expected:
                assert str(part) in message, (part, message)
        return

    _, exp_text, exp_line, exp_number, exp_changed, r, old_entry = expected_result
    with _still() as collector:
        result = G.add_entry(text, new)
    assert collector.lines == []
    assert isinstance(result, G.Addition)
    if expected is not None:
        assert len(expected) == 4, ("no collision expected", expected)
        assert result == _addition(*expected)
    assert result == _addition(exp_text, exp_line, exp_number, exp_changed)

    old = G.parse_file(text)
    old_lines = text.split("\n")
    new_lines = result.text.split("\n")
    if old_entry is not None:
        # parse_file of the result: old with E replaced by R, same line
        assert G.parse_file(result.text) == [r if x.line == old_entry.line else x for x in old]
        assert result.number == old_entry.line
        assert len(new_lines) == len(old_lines)
        for i, (before, after) in enumerate(zip(old_lines, new_lines), 1):
            if i != result.number:
                assert after == before, (i, before, after)
        assert result.changed == (r != old_entry)
        if not result.changed:
            assert result.text == text
    else:
        separator = "\n" if text and not text.endswith("\n") else ""
        assert result.text == text + separator + result.line + "\n"
        assert G.parse_file(result.text) == old + [
            dataclasses.replace(r, line=result.number)]
        assert new_lines[result.number - 1] == result.line
        assert result.changed is True

    # idempotent: a second supplement with the same new changes nothing
    with _still() as collector:
        second = G.add_entry(result.text, new)
    assert collector.lines == []
    assert second == _addition(result.text, result.line, result.number, False)

    # replace over the result hits every spelling of new as R.name
    after = G.parse_file(result.text)
    for s in _spellings(new):
        if _edge_is_char(s):
            continue
        if not any(ref_wording(s) == ref_wording(a) for a in _spellings(r)):
            continue  # s is no anchor of R (merged into another spelling)
        nf = ref_normalize(s)
        conflict = False
        for x in after:
            if x.line == result.number:
                continue
            for o, marked in zip(_spellings(x), x.literal):
                no = ref_normalize(o)
                if x.line < result.number and no == nf:
                    conflict = True
                if (not marked and len(no) == len(nf) + 1
                        and len(no) >= G.FUZZY_MIN_CHARS):
                    conflict = True
        if conflict:
            continue
        assert G.replace(s, after, log=False) == r.name, (s, after)


# --- GL-17: broken text -------------------------------------------------------

BROKEN = ("= a", " = a", "X = !", "a = ,b", "a = b,", "--- = x", "!", "! ",
          "!= x", "a = b, !", "!---")


@st.composite
def st_broken(draw):
    text, _ = draw(st_file())
    lines = text.split("\n")
    position = draw(st.integers(min_value=0, max_value=len(lines)))
    lines.insert(position, draw(st.sampled_from(BROKEN))
                 + ("\r" if draw(st.booleans()) else ""))
    _, raw_text = draw(st_case_17())[:2]
    return "\n".join(lines), raw_text


@given(case=st_broken())
@example(case=("= a", "Berly = Berli"))
@example(case=("X = !", "Berly = Berli"))
@example(case=("Berly\n= a\nParakeet\n", "Berly = Berli"))
@example(case=("Berly\na = b,\n", "Berly = Berli"))
@example(case=("# Personen\nBerly = Berli\nX = !\n", "Berli"))
def test_supplement_broken_gl17(case):
    text, raw = case
    new = G.parse_param(raw)[0]
    with _still() as collector, pytest.raises(G.GlossaryError) as info:
        G.add_entry(text, new)
    assert collector.lines == []
    assert not isinstance(info.value, G.Collision), str(info.value)


# --- Contract of the new names -------------------------------------------------

def test_contract_writing():
    assert list(inspect.signature(G.entry_line).parameters) == ["entry"]
    assert list(inspect.signature(G.add_entry).parameters) == ["text", "new"]
    assert issubclass(G.Collision, G.GlossaryError)
    assert issubclass(G.Collision, ValueError)
    cls = G.Addition
    assert dataclasses.is_dataclass(cls)
    assert cls.__dataclass_params__.frozen
    fields = dataclasses.fields(cls)
    assert [f.name for f in fields] == ["text", "line", "number", "changed"]
    for f in fields:
        assert f.default is dataclasses.MISSING, f.name
        assert f.default_factory is dataclasses.MISSING, f.name
    a = cls("a\n", "a", 1, True)
    assert a == cls(text="a\n", line="a", number=1, changed=True)
    assert a != cls("a\n", "a", 1, False)
    assert (a.text, a.line, a.number, a.changed) == ("a\n", "a", 1, True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.text = "b\n"
    with pytest.raises(TypeError):
        cls("a\n", "a", 1)
    # no further public name: the public functions and classes defined in the
    # module are exactly the existing ones plus the four new
    own = sorted(
        n for n, o in vars(G).items()
        if not n.startswith("_") and (inspect.isfunction(o) or inspect.isclass(o))
        and getattr(o, "__module__", None) == G.__name__
    )
    assert own == sorted([
        "Entry", "FileGlossary", "GlossaryError", "levenshtein", "merge",
        "normalize", "parse_file", "parse_param", "replace", "wording",
        "entry_line", "Addition", "Collision", "add_entry",
    ])
