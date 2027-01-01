# covers: GL-1, GL-2, GL-3, GL-4, GL-8, GL-9, GL-10, GL-12, GL-13, contract G.replace, contract G.normalize, contract G.levenshtein, contract G.wording, contract output.build_markdown
"""Reference for matching, ranking, and replacement (glossary.md).

GL-1  with no match, ``replace`` is the identity and ``build_markdown`` is
      byte for byte the same as before.
GL-2  normal form, words, windows, exact and fuzzy matches, and the two
      module constants the test sets and whose effect it observes.
GL-3  ranking and lock: WHICH spans are accepted.
GL-4  the output (core replaced by ``name``, every other byte unchanged) and
      the log line per actual replacement.

ORACLE: every reference below is written fresh from glossary.md and never
imported from ``sttich`` -- ``ref_normalize`` from the character rule,
``ref_levenshtein`` as textbook DP with the full table, ``ref_candidates`` as
brute force over all windows x entries x anchors, ``ref_accept`` as the sort
by the seven keys with the lock, ``ref_replace`` as a reconstruction of the
output from input and span list. The log runs through a logging handler on
the logger ``sttich.glossary``. The starting values stand here as literals
(``MIN_CHARS``, ``DIVISOR``) and not as a reference to the module: otherwise
the test would check the constant against itself.

REGION, deliberately limited, and WHY:
* The generators place the anchors of ONE entry far enough apart that never
  two of them hit the same window (``_unique_anchors``, triangle bound).
  glossary.md leaves open which anchor in this case is "the hit one":
  "the distance of a candidate is the minimum over all anchors" and
  ranking (1) "longer normal form of the HIT anchor" can point at
  different anchors. A test that fixed this here would pin a decision
  that we did not make.
* No generated anchor has an empty normal form. A ``name`` with an empty
  normal form is broken (glossary.md); a VARIANT with an empty normal form
  would be valid and hit every word made of pure punctuation exactly --
  that is also an open question and not a test case.
* Segment texts carry no line break: the body of ``build_markdown`` is then
  exactly one line per turn and can be compared line by line.

EXTENDED (per-spelling ``!`` marker, glossary.md, 2026-10-19). Everything
above the "marked" section stays in place and is, with its references, the
oracle for GL-13 (without marker, byte for byte as before); ``_entry``
builds ``Entry`` with the fifth field ``literal`` set to ``False`` everywhere
for that. Exactly ONE oracle above was changed:
``test_gl2_single_window_match`` did not know the two GL-2 rules from
2026-10-06 (word count, length difference) and was therefore outdated
(finding 2026-10-20, case ``name='aaa aaaaaaa'``, ``word='aaaaaaaa'``).
The "marked" section rewrites ``ref_wording`` and the literal match
fresh from glossary.md (never from ``sttich``) and builds on ``ref_normalize``,
``ref_levenshtein``, ``ref_words``, ``ref_core``, ``ref_match``,
``ref_accept`` and ``ref_replace`` from above. GL-8 and GL-10 have been
confirmed since 2026-10-06: the new reference takes per window the minimum
by ``(distance, -anchor_length)`` and sorts stably, so the generators there
no longer need the ``_unique_anchors`` restriction. What stays restricted
there, and WHY: every word of the text has a non-empty normal form --
a window with an empty core is the GL-7 case (rejected, open backlog
item), and with generated extreme values of the constants such a
window could hit fuzzily.
"""

import collections
import contextlib
import inspect
import logging
import unicodedata

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from sttich import output
from sttich import glossary as G
from sttich.merge import MergedSegment

# Starting values from glossary.md ("Starting values") as literals.
MIN_CHARS = 6
DIVISOR = 4
# Limit (2026-10-06), glossary.md "Matches": at most this much length
# difference, and the window at most as many words as the anchor.
MAX_DIFF = 1

LOGGER = "sttich.glossary"


# --- Reference from glossary.md, written here fresh --------------------------

def ref_normalize(s):
    """glossary.md, "Normal form": ``s.lower()``, then drop every character
    whose Unicode category starts with P or Z or for which ``str.isspace()``
    holds.
    """
    return "".join(
        z for z in s.lower()
        if unicodedata.category(z)[0] not in "PZ" and not z.isspace()
    )


def ref_levenshtein(a, b):
    """Classic edit distance as textbook DP with the full table."""
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        table[i][0] = i
    for j in range(len(b) + 1):
        table[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            table[i][j] = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 1),
            )
    return table[len(a)][len(b)]


def ref_words(text):
    """Pieces at ``str.isspace()``, parts at the ASCII hyphen; per word
    ``(start, end)`` in the ORIGINAL text."""
    out = []
    start = None
    for i, z in enumerate(text):
        if z.isspace() or z == "-":
            if start is not None:
                out.append((start, i))
                start = None
        elif start is None:
            start = i
    if start is not None:
        out.append((start, len(text)))
    return out


def _is_edge(z):
    """Character that drops out of the core of a span at the edges."""
    return unicodedata.category(z)[0] in "PZ" or z.isspace()


def ref_core(text, start, end):
    """Span without leading and trailing P, Z and whitespace characters."""
    while start < end and _is_edge(text[start]):
        start += 1
    while end > start and _is_edge(text[end - 1]):
        end -= 1
    return start, end


def ref_anchor(raw):
    return [ref_normalize(s) for s in (raw.name, *raw.variants)]


def ref_word_counts(raw):
    """Word count per anchor, in the order of ``ref_anchor``."""
    return [len(ref_words(s)) for s in (raw.name, *raw.variants)]


def ref_n(raw):
    """Largest word count among the anchors (hyphen parts counted separately)."""
    return max(len(ref_words(s)) for s in (raw.name, *raw.variants))


def ref_match(window, anchor, min_chars, divisor,
              window_words=1, anchor_words=1, max_diff=MAX_DIFF):
    """Distance of the match or ``None``. Length filter BEFORE computing."""
    if window == anchor:
        return 0
    if len(anchor) < min_chars:
        return None
    if window_words > anchor_words:
        return None
    allowed = len(anchor) // divisor
    if abs(len(window) - len(anchor)) > min(allowed, max_diff):
        return None
    d = ref_levenshtein(window, anchor)
    return d if d <= allowed else None


_Candidate = collections.namedtuple(
    "_Candidate", "key word_index word_count span name distance ambiguous"
)


def ref_candidates(text, raws, min_chars=MIN_CHARS, divisor=DIVISOR):
    """Brute force over all windows (1 to n+1 words) x entries x anchors."""
    words = ref_words(text)
    out = []
    for raw in raws:
        anchors = ref_anchor(raw)
        width = ref_n(raw) + 1
        for i in range(len(words)):
            for length in range(1, width + 1):
                if i + length > len(words):
                    break
                span = (words[i][0], words[i + length - 1][1])
                window = ref_normalize(text[span[0]:span[1]])
                hits = sorted(
                    {
                        (d, -len(a))
                        for a, d in (
                            (a, ref_match(window, a, min_chars, divisor,
                                           length, w, MAX_DIFF))
                            for a, w in zip(anchors, ref_word_counts(raw))
                        )
                        if d is not None
                    }
                )
                if not hits:
                    continue
                d, minus_length = hits[0]
                out.append(_Candidate(
                    key=(
                        minus_length,                                   # (1)
                        0 if d == 0 else 1,                             # (2)
                        d,                                              # (3)
                        0 if raw.source == "request" else 1,            # (4)
                        raw.line,                                       # (5)
                        i,                                              # (6)
                        length,                                         # (7)
                    ),
                    word_index=i,
                    word_count=length,
                    span=span,
                    name=raw.name,
                    distance=d,
                    ambiguous=len(hits) > 1,
                ))
    return out


def ref_accept(candidates):
    """Drop fuzzy candidates whose window another one matches exactly, then
    accept in ranking order while all words are free; then lock."""
    exact = {(k.word_index, k.word_count)
             for k in candidates if k.distance == 0}
    candidates = [k for k in candidates if k.distance == 0
                  or (k.word_index, k.word_count) not in exact]
    occupied = set()
    out = []
    for k in sorted(candidates, key=lambda k: k.key):
        positions = range(k.word_index, k.word_index + k.word_count)
        if any(p in occupied for p in positions):
            continue
        occupied.update(positions)
        out.append(k)
    return sorted(out, key=lambda k: k.span)


def ref_replace(text, accepted):
    """Output and log lines as a reconstruction from input and span list."""
    pieces = []
    lines = []
    pointer = 0
    for k in accepted:
        a, e = ref_core(text, *k.span)
        pieces.append(text[pointer:a])
        pieces.append(k.name)
        pointer = e
        core = text[a:e]
        if core != k.name:
            kind = "exact" if k.distance == 0 else "fuzzy"
            lines.append(f"{core} → {k.name} ({kind}, d={k.distance})")
    pieces.append(text[pointer:])
    return "".join(pieces), lines


def ref_run(text, raws, min_chars=MIN_CHARS, divisor=DIVISOR):
    """(output, log lines, accepted candidates, ambiguous?)."""
    candidates = ref_candidates(text, raws, min_chars, divisor)
    accepted = ref_accept(candidates)
    result, lines = ref_replace(text, accepted)
    return result, lines, accepted, any(k.ambiguous for k in candidates)


def _unique_anchors(raws, min_chars=MIN_CHARS, divisor=DIVISOR):
    """Can two different anchors of ONE entry hit the same window?

    Triangle bound: if more than the sum of their allowed distances lies
    between two anchors, no window can hit both. See module docstring.
    """
    for raw in raws:
        anchors = sorted(set(ref_anchor(raw)))
        for i, x in enumerate(anchors):
            for y in anchors[i + 1:]:
                mx = len(x) // divisor if len(x) >= min_chars else 0
                my = len(y) // divisor if len(y) >= min_chars else 0
                if ref_levenshtein(x, y) <= mx + my:
                    return False
    return True


# --- Utility -----------------------------------------------------------------

Raw = collections.namedtuple("Raw", "name variants source line")


def _entry(raw):
    """G.Entry always with keyword arguments; a raw without a marker carries
    ``literal`` set to ``False`` everywhere (GL-13)."""
    return G.Entry(
        name=raw.name,
        variants=tuple(raw.variants),
        source=raw.source,
        line=raw.line,
        literal=(False,) * (1 + len(raw.variants)),
    )


class _Collector(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.NOTSET)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@contextlib.contextmanager
def _log_records(name=LOGGER, level=logging.INFO):
    """Logging handler on the logger; the test must set the level, otherwise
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


@contextlib.contextmanager
def _patched(obj, name, value):
    """``setattr`` with rollback. Not pytest's ``monkeypatch``: that is
    function-scoped and does not play well with ``@given``."""
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _messages(records, level):
    return [s.getMessage() for s in records if s.levelno == level]


# --- Generators --------------------------------------------------------------

LETTERS = "abcdefgiklmnoprstuvyzäöüß"
# Separators between two pieces of the text: "" glues them into ONE word,
# "-" makes hyphen parts (two words, two matches directly next to each other),
# "–" is a dash (category Pd, but NO word separator).
SEPARATORS = ("", " ", "  ", "\n", "\t", "-", "–", ", ", ". ", "; ")
PREFIX = ("", "(", "„", "–", "\"")
SUFFIX = ("", ")", ",", ".", "!", "“", ":", "…")


@st.composite
def st_word(draw, min_size=3, max_size=8):
    raw = draw(st.text(alphabet=LETTERS, min_size=min_size, max_size=max_size))
    return raw.capitalize() if draw(st.booleans()) else raw


@st.composite
def st_name(draw):
    """One or two words, separated by a space or a hyphen."""
    first = draw(st_word())
    if not draw(st.booleans()):
        return first
    return first + draw(st.sampled_from((" ", "-", "  "))) + draw(st_word())


@st.composite
def st_raws(draw, max_count=2, max_variants=1):
    """Entries with ascending, unique line numbers per source -- this makes
    (source, line) unique and the domain ranking total."""
    count = draw(st.integers(min_value=0, max_value=max_count))
    counter = {"request": 0, "file": 0}
    out = []
    for _ in range(count):
        name = draw(st_name())
        variants = tuple(draw(st.lists(st_name(), max_size=max_variants)))
        source = draw(st.sampled_from(("request", "file")))
        counter[source] += 1
        out.append(Raw(name, variants, source, counter[source]))
    return out


@st.composite
def st_distorted(draw, raw):
    """A spelling close to the anchor: upper/lower case,
    other separators, up to two edits."""
    s = raw
    if draw(st.booleans()):
        s = s.upper() if draw(st.booleans()) else s.lower()
    if draw(st.booleans()):
        replacement = draw(st.sampled_from(("", " ", "-", "–", ".")))
        s = s.replace(" ", replacement).replace("-", replacement)
    for _ in range(draw(st.integers(min_value=0, max_value=2))):
        if not s:
            break
        position = draw(st.integers(min_value=0, max_value=len(s) - 1))
        z = draw(st.sampled_from(LETTERS))
        kind = draw(st.sampled_from(("tausch", "weg", "dazu")))
        if kind == "tausch":
            s = s[:position] + z + s[position + 1:]
        elif kind == "weg":
            s = s[:position] + s[position + 1:]
        else:
            s = s[:position] + z + s[position:]
    return s


@st.composite
def st_text_for(draw, raws, max_pieces=6):
    """Text from noise words and distorted anchors, with punctuation at the
    edges and varying separators in between."""
    anchor_raws = [s for raw in raws for s in (raw.name, *raw.variants)]
    pieces = []
    for _ in range(draw(st.integers(min_value=0, max_value=max_pieces))):
        if anchor_raws and draw(st.booleans()):
            core = draw(st_distorted(draw(st.sampled_from(anchor_raws))))
        else:
            core = draw(st_word(min_size=1, max_size=8))
        pieces.append(
            draw(st.sampled_from(PREFIX)) + core + draw(st.sampled_from(SUFFIX))
        )
    text = pieces[0] if pieces else ""
    for piece in pieces[1:]:
        text += draw(st.sampled_from(SEPARATORS)) + piece
    return text


@st.composite
def st_case(draw, max_variants=1):
    raws = draw(st_raws(max_variants=max_variants))
    return draw(st_text_for(raws)), raws


@st.composite
def st_meta(draw):
    day = draw(st.integers(min_value=1, max_value=28))
    return {
        "created": f"2026-10-{day:02d} 08:00",
        "modified": f"2026-10-{day:02d} 09:00",
        "meeting_date": f"2026-10-{day:02d}",
        "audio_file": draw(st.sampled_from(
            ("a.mp3", "Aufzeichnung 5min.m4a", "x-y.MP3"))),
        "duration_min": draw(st.integers(min_value=0, max_value=200)),
        "speaker_count": draw(st.integers(min_value=0, max_value=5)),
    }


@st.composite
def st_markdown_case(draw, max_variants=1):
    """Segments, meta and entries. Several segments of the same speaker
    in a row are ONE turn -- only there is replacement done."""
    raws = draw(st_raws(max_variants=max_variants))
    segments = []
    for i in range(draw(st.integers(min_value=0, max_value=4))):
        text = draw(st_text_for(raws)).replace("\n", " ")
        speaker = draw(st.integers(min_value=0, max_value=2))
        start = 3.0 * i + draw(st.sampled_from((0.0, 0.4, 1.5, 2.6)))
        segments.append(MergedSegment(
            start=start,
            end=start + 1.0,
            speaker=speaker,
            speaker_label=f"SPEAKER_{speaker:02d}",
            text=text,
        ))
    return segments, draw(st_meta()), raws


# --- GL-1: the identity without a match --------------------------------------

@given(st.text())
def test_gl1_empty_list_is_the_identity(text):
    with _log_records() as records:
        assert G.replace(text, []) == text
        assert G.replace(text, ()) == text
        assert G.replace(text, [], log=False) == text
    assert records == []


@given(st_case())
def test_gl1_without_a_match_replace_is_the_identity(case):
    text, raws = case
    assume(_unique_anchors(raws))
    _, _, accepted, _ = ref_run(text, raws)
    assume(not accepted)
    with _log_records() as records:
        assert G.replace(text, [_entry(r) for r in raws]) == text
    assert records == []


@given(st_markdown_case())
def test_gl1_build_markdown_without_glossary_is_byte_for_byte_as_before(case):
    segments, meta, raws = case
    assume(_unique_anchors(raws))
    for _, _, text in output._group_turns(segments):
        assume(not ref_run(text, raws)[2])
    before = output.build_markdown(segments, meta)
    with _log_records() as records:
        assert output.build_markdown(segments, meta, None) == before
        assert output.build_markdown(segments, meta, []) == before
        assert output.build_markdown(segments, meta, ()) == before
        assert output.build_markdown(segments, meta, glossary=None) == before
        assert output.build_markdown(segments, meta, glossary=[]) == before
        # Entries that hit no window: also byte-identical.
        assert output.build_markdown(
            segments, meta, [_entry(r) for r in raws]) == before
    assert records == []


# --- GL-2: normal form, Levenshtein, matches, the two constants -------------

@given(st.text())
def test_gl2_normalize_against_the_character_rule(s):
    actual = G.normalize(s)
    assert actual == ref_normalize(s)
    assert G.normalize(actual) == actual
    for c in actual:
        assert unicodedata.category(c)[0] not in "PZ"
        assert not c.isspace()
        # "yields only lower case": where a lower case EXISTS.
        # Characters without a mapping (e.g. U+1D468) stay as they are.
        assert c == c.lower()


@given(st.text(max_size=12), st.text(max_size=12))
def test_gl2_levenshtein_against_the_textbook_dp(a, b):
    d = G.levenshtein(a, b)
    assert d == ref_levenshtein(a, b)
    assert G.levenshtein(b, a) == d
    assert G.levenshtein(a, a) == 0
    assert G.levenshtein("", a) == len(a)
    assert G.levenshtein(a, "") == len(a)
    assert 0 <= d <= max(len(a), len(b))


@given(st_name(), st.text(alphabet=LETTERS, max_size=14), st.booleans())
def test_gl2_single_window_match(name, word, uppercase):
    """One entry, one word: replaced exactly when the rule hits."""
    core = word.upper() if uppercase else word
    raw = Raw(name, (), "file", 1)
    anchor = ref_normalize(name)
    window = ref_normalize(core)
    d = ref_levenshtein(window, anchor)
    # GL-2 with the two rules from 2026-10-06 (word count of the window at
    # most that of the anchor; length difference at most MAX_DIFF) -- without
    # them this oracle was outdated (finding 2026-10-20, module docstring).
    expected = window == anchor or (
        len(anchor) >= MIN_CHARS
        and len(ref_words(core)) <= len(ref_words(name))
        and abs(len(window) - len(anchor)) <= MAX_DIFF
        and d <= len(anchor) // DIVISOR
    )
    # One word in the text, so exactly ONE window -- match and acceptance are
    # the same here, and the rule is spelled out instead of in the oracle.
    assume(len(ref_words(core)) == 1)
    with _log_records() as records:
        actual = G.replace(core, [_entry(raw)])
    if expected:
        assert actual == name
        kind = "exact" if d == 0 else "fuzzy"
        assert _messages(records, logging.INFO) == (
            [] if core == name else [f"{core} → {name} ({kind}, d={d})"]
        )
    else:
        assert actual == core
        assert records == []


def test_gl2_anchor_under_six_characters_hits_only_exactly():
    """"otherwise Berly hits Berg and Birke" (backlog)."""
    short = _entry(Raw("Berly", (), "file", 1))
    with _log_records() as records:
        assert G.replace("Berli", [short]) == "Berli"
    assert records == []
    with _log_records() as records:
        assert G.replace("berly", [short]) == "Berly"
    assert _messages(records, logging.INFO) == ["berly → Berly (exact, d=0)"]
    six = _entry(Raw("Berlys", (), "file", 1))
    with _log_records() as records:
        assert G.replace("Berlis", [six]) == "Berlys"
    assert _messages(records, logging.INFO) == ["Berlis → Berlys (fuzzy, d=1)"]


@pytest.mark.parametrize("length", range(MIN_CHARS, 21))
def test_gl2_distance_at_the_boundary(length):
    """Distance exactly ``len // 4`` hits, ``len // 4 + 1`` does not."""
    anchor = "abcdefghijklmnopqrstuvwxy"[:length]
    allowed = length // DIVISOR
    entry = _entry(Raw(anchor, (), "file", 1))
    for k, expected in ((allowed, True), (allowed + 1, False)):
        word = "z" * k + anchor[k:]
        assert ref_levenshtein(word, anchor) == k        # check of the construction
        with _log_records() as records:
            actual = G.replace(word, [entry])
        if expected:
            assert actual == anchor
            assert _messages(records, logging.INFO) == [
                f"{word} → {anchor} (fuzzy, d={k})"
            ]
        else:
            assert actual == word
            assert records == []


@given(st.text(alphabet=LETTERS, min_size=9, max_size=15))
def test_gl2_window_beyond_n_plus_one_does_not_hit(name):
    """An anchor of ONE word: two parts are a window (n+1), three are not."""
    entry = _entry(Raw(name, (), "file", 1))
    third = len(name) // 3
    two = name[:2 * third] + " " + name[2 * third:]
    three = (name[:third] + " " + name[third:2 * third]
             + " " + name[2 * third:])
    with _log_records() as records:
        assert G.replace(two, [entry]) == name
    assert _messages(records, logging.INFO) == [
        f"{two} → {name} (exact, d=0)"
    ]
    with _log_records() as records:
        assert G.replace(three, [entry]) == three
    assert records == []


def test_contract_starting_values_of_the_two_constants():
    assert isinstance(G.FUZZY_MIN_CHARS, int)
    assert isinstance(G.FUZZY_DISTANCE_DIVISOR, int)
    assert G.FUZZY_MIN_CHARS == MIN_CHARS
    assert G.FUZZY_DISTANCE_DIVISOR == DIVISOR


def test_gl2_min_chars_is_read_at_every_match():
    raw = _entry(Raw("Berly", (), "file", 1))
    with _log_records() as records:
        assert G.replace("Berli", [raw]) == "Berli"
    assert records == []
    with _patched(G, "FUZZY_MIN_CHARS", 5), _log_records() as records:
        assert G.replace("Berli", [raw]) == "Berly"
    assert _messages(records, logging.INFO) == ["Berli → Berly (fuzzy, d=1)"]
    with _log_records() as records:
        assert G.replace("Berli", [raw]) == "Berli"
    assert records == []


def test_gl2_divisor_is_read_at_every_match():
    raw = _entry(Raw("Berly-Server", (), "file", 1))
    # Anchor "berlyserver" (11), allowed 11 // 4 == 2; this word has distance 3.
    word = "Barlxservar"
    assert ref_levenshtein(ref_normalize(word), "berlyserver") == 3
    with _log_records() as records:
        assert G.replace(word, [raw]) == word
    assert records == []
    with _patched(G, "FUZZY_DISTANCE_DIVISOR", 3), _log_records() as records:
        assert G.replace(word, [raw]) == "Berly-Server"
    assert _messages(records, logging.INFO) == [
        f"{word} → Berly-Server (fuzzy, d=3)"
    ]


@given(st_case(max_variants=0),
       st.integers(min_value=1, max_value=12),
       st.integers(min_value=1, max_value=6))
def test_gl2_constants_are_module_attributes(case, min_chars, divisor):
    """The test sets both constants and sees the effect on the next
    call, without re-import (pattern server.STREAM_MAX_AUDIO_SECONDS)."""
    text, raws = case
    expected, lines, _, ambiguous = ref_run(text, raws, min_chars, divisor)
    assert not ambiguous
    entries = [_entry(r) for r in raws]
    with _patched(G, "FUZZY_MIN_CHARS", min_chars), \
            _patched(G, "FUZZY_DISTANCE_DIVISOR", divisor), \
            _log_records() as records:
        actual = G.replace(text, entries)
    assert actual == expected
    assert sorted(_messages(records, logging.INFO)) == sorted(lines)


def test_gl2_fotosfaehre_is_no_match_at_the_starting_values():
    """The log line from glossary.md pins the FORMAT, not a match:
    levenshtein("fotosfähre", "photosphäre") == 5, allowed is 2."""
    assert G.levenshtein("fotosfähre", "photosphäre") == 5
    raw = _entry(Raw("Photosphäre", (), "file", 1))
    with _log_records() as records:
        assert G.replace("Fotosfähre", [raw]) == "Fotosfähre"
    assert records == []


def test_gl2_match_does_not_look_inside_words():
    """"Beraiserver" the match does not find via a shorter entry --
    the length filter already kicks in; with a hyphen it hits via the
    parts (glossary.md, "Limit, deliberate")."""
    server = _entry(Raw("Server", (), "file", 1))
    with _log_records() as records:
        assert G.replace("Beraiserver", [server]) == "Beraiserver"
    assert records == []
    with_hyphen = _entry(Raw("Berly-Server", (), "file", 1))
    with _log_records() as records:
        assert G.replace("Berli-Server", [with_hyphen]) == "Berly-Server"
    assert _messages(records, logging.INFO) == [
        "Berli-Server → Berly-Server (fuzzy, d=1)"
    ]



def test_contract_max_length_diff():
    assert isinstance(G.FUZZY_MAX_LENGTH_DIFF, int)
    assert G.FUZZY_MAX_LENGTH_DIFF == MAX_DIFF


# Sentences from real dictations at the limit (2026-10-06): before the two
# rules (word count, length difference) "Server" hit aiserver here,
# "Digital" hit AB Digital and "die ich" hit sttich.
_DICTATION_GLOSSAR = (
    "Berly = Berley; berly-ki; sttich; aiserver; AB Digital; Query-Parameter; "
    "Berly-Server"
)


@pytest.mark.parametrize("sentence, expected", [
    ("wenn der Server fertig ist", "wenn der Server fertig ist"),
    ("Berle Digital oder andere Dinger", "Berly Digital oder andere Dinger"),
    ("die ich mir überlegt habe", "die ich mir überlegt habe"),
    ("dann halt ein Parameter", "dann halt ein Parameter"),
    ("Wörter wie Berli-KI", "Wörter wie berly-ki"),
    ("der Beraiserver läuft", "der Berly-Server läuft"),
    ("als Quill-Parameter", "als Query-Parameter"),
])
def test_gl2_dictation_sentences_at_the_limit(sentence, expected):
    entries = G.parse_param(_DICTATION_GLOSSAR)
    assert G.replace(sentence, entries, log=False) == expected



def test_gl2_window_with_more_words_than_the_anchor_never_hits_fuzzy():
    """Divisor 3 (measurement at the limit): "die ich" was 2 from the variant
    "citich", length equal -- only the word count rule holds it back; no word
    alone comes close enough."""
    sttich = G.parse_param("sttich = Citich")
    assert ref_levenshtein("dieich", "citich") == 2
    with _patched(G, "FUZZY_DISTANCE_DIVISOR", 3), _log_records() as records:
        assert G.replace("die ich mir überlegt habe", sttich) == (
            "die ich mir überlegt habe")
        assert G.replace("der Citish Server", sttich) == "der sttich Server"
    assert _messages(records, logging.INFO) == ["Citish → sttich (fuzzy, d=1)"]

# --- GL-3 and GL-4: ranking, lock, output, log -------------------------------

@given(st_case())
def test_gl3_gl4_spans_output_and_log(case):
    text, raws = case
    assume(_unique_anchors(raws))
    expected, lines, accepted, ambiguous = ref_run(text, raws)
    assert not ambiguous
    # GL-3: no two accepted spans overlap (check against the oracle).
    for a, b in zip(accepted, accepted[1:]):
        assert a.span[1] <= b.span[0]
    entries = [_entry(r) for r in raws]
    with _log_records() as records:
        actual = G.replace(text, entries)
    assert actual == expected
    assert sorted(_messages(records, logging.INFO)) == sorted(lines)
    assert _messages(records, logging.WARNING) == []
    # GL-4: ``log=False`` writes no line but changes nothing in the text.
    with _log_records() as quiet:
        assert G.replace(text, entries, log=False) == expected
    assert quiet == []
    # GL-4, second view: the output runs piece by piece -- the rest of the
    # input, the spelling, the rest, ... -- and nothing is left over.
    leftover = []
    pointer = 0
    for k in accepted:
        a, e = ref_core(text, *k.span)
        leftover.append(text[pointer:a])
        pointer = e
    leftover.append(text[pointer:])
    rest = actual
    for i, piece in enumerate(leftover):
        assert rest.startswith(piece)
        rest = rest[len(piece):]
        if i < len(accepted):
            assert rest.startswith(accepted[i].name)
            rest = rest[len(accepted[i].name):]
    assert rest == ""


@given(st_case())
def test_gl3_locked_words_are_never_replaced_twice(case):
    """The word positions of the accepted spans are pairwise disjoint -- no
    word of a replaced span is replaced by a second entry."""
    text, raws = case
    assume(_unique_anchors(raws))
    _, _, accepted, _ = ref_run(text, raws)
    occupied = set()
    for k in accepted:
        positions = set(range(k.word_index, k.word_index + k.word_count))
        assert not (positions & occupied)
        occupied |= positions
    # and the output obeys exactly this span list
    with _log_records():
        assert G.replace(text, [_entry(r) for r in raws]) == \
            ref_replace(text, accepted)[0]


def test_gl3_longer_anchor_locks_the_shorter():
    """"Berly-Server" (anchor 11) beats "Berly" (5) and locks both words;
    there is no second pass over the replaced text."""
    entries = [
        _entry(Raw("Berly", (), "file", 1)),
        _entry(Raw("Berly-Server", (), "file", 2)),
    ]
    with _log_records() as records:
        assert G.replace("Berly-Server", entries) == "Berly-Server"
    assert records == []
    with _log_records() as records:
        assert G.replace("berly-server", entries) == "Berly-Server"
    assert _messages(records, logging.INFO) == [
        "berly-server → Berly-Server (exact, d=0)"
    ]


def test_gl3_longer_anchor_before_exact_short_match():
    """Ranking (1) before (2): the long fuzzy anchor wins against the
    short exact one at the same position."""
    entries = [
        _entry(Raw("Berli", (), "file", 1)),
        _entry(Raw("Berly-Server", (), "file", 2)),
    ]
    with _log_records() as records:
        assert G.replace("Berli-Server", entries) == "Berly-Server"
    assert _messages(records, logging.INFO) == [
        "Berli-Server → Berly-Server (fuzzy, d=1)"
    ]


def test_gl3_request_before_file_and_earlier_line():
    """Ranking (4) before (5): the source beats the line."""
    entries = [
        _entry(Raw("Berly-Digital", (), "file", 1)),
        _entry(Raw("Berly Digital", (), "request", 5)),
    ]
    with _log_records() as records:
        assert G.replace("berlydigital", entries) == "Berly Digital"
    assert _messages(records, logging.INFO) == [
        "berlydigital → Berly Digital (exact, d=0)"
    ]
    file_only = [
        _entry(Raw("Berly Digital", (), "file", 2)),
        _entry(Raw("Berly-Digital", (), "file", 1)),
    ]
    with _log_records():
        assert G.replace("berlydigital", file_only) == "Berly-Digital"


def test_gl4_core_and_edges_stay_byte_for_byte():
    """"(Berly-Digital)," becomes "(Berly Digital),": bracket and comma stay,
    the hyphen BETWEEN the words of the core goes away too."""
    entry = _entry(Raw("Berly Digital", (), "file", 1))
    with _log_records() as records:
        assert G.replace("(Berly-Digital),", [entry]) == "(Berly Digital),"
    assert _messages(records, logging.INFO) == [
        "Berly-Digital → Berly Digital (exact, d=0)"
    ]
    with _log_records() as records:
        assert G.replace("Berly. Digital", [entry]) == "Berly Digital"
    assert _messages(records, logging.INFO) == [
        "Berly. Digital → Berly Digital (exact, d=0)"
    ]
    # Dash (Pd, no word separator): ONE word, normal form equal.
    with _log_records() as records:
        assert G.replace("Berly–Digital", [entry]) == "Berly Digital"
    assert _messages(records, logging.INFO) == [
        "Berly–Digital → Berly Digital (exact, d=0)"
    ]


def test_gl4_already_correctly_written_is_not_logged():
    """If the core is already exactly ``name``, nothing changes and NOTHING
    is logged; the words still count as locked."""
    entry = _entry(Raw("Berly-Server", (), "file", 1))
    with _log_records() as records:
        assert G.replace("Berly-Server", [entry]) == "Berly-Server"
    assert records == []


def test_gl4_two_matches_directly_next_to_each_other():
    entry = _entry(Raw("Berly", (), "file", 1))
    with _log_records() as records:
        assert G.replace("berly-berly", [entry]) == "Berly-Berly"
    assert _messages(records, logging.INFO) == [
        "berly → Berly (exact, d=0)",
        "berly → Berly (exact, d=0)",
    ]


def test_gl4_example_berli_server_here_and_berli():
    """MEASURED 2026-10-06, the match case."""
    entry = _entry(Raw("Berly-Server", (), "file", 1))
    with _log_records() as records:
        actual = G.replace("Berli-Server hier und Berli", [entry])
    assert actual == "Berly-Server hier und Berli"
    assert _messages(records, logging.INFO) == [
        "Berli-Server → Berly-Server (fuzzy, d=1)"
    ]


def test_gl4_umlautes_and_multiple_spaces_stay():
    entry = _entry(Raw("Photosphäre", (), "file", 1))
    text = "\n  „Photosphäre“  und\t(photosphäre)!\n"
    with _log_records() as records:
        actual = G.replace(text, [entry])
    assert actual == "\n  „Photosphäre“  und\t(Photosphäre)!\n"
    assert _messages(records, logging.INFO) == [
        "photosphäre → Photosphäre (exact, d=0)"
    ]


# --- The ONE replacement site: output.build_markdown -------------------------

def _split(markdown, turn_count):
    """Header (front matter plus blank line) and body lines of the before
    version."""
    lines = markdown.split("\n")
    assert lines[-1] == ""
    cut = len(lines) - 1 - turn_count
    header = lines[:cut]
    body = lines[cut:-1]
    assert len(body) == turn_count
    return header, body


@given(st_markdown_case())
def test_gl4_build_markdown_replaces_per_speaker_turn(case):
    """AFTER ``_group_turns`` and BEFORE formatting the line, exactly once
    per turn, with ``log=True``. ``_group_turns`` and ``format_timestamp``
    are unchanged and used here as a reference."""
    segments, meta, raws = case
    assume(_unique_anchors(raws))
    turns = output._group_turns(segments)
    header, _ = _split(output.build_markdown(segments, meta), len(turns))
    new_lines = []
    expected_lines = []
    for label, start, text in turns:
        replaced, lines, _, ambiguous = ref_run(text, raws)
        assert not ambiguous
        expected_lines.extend(lines)
        new_lines.append(f"**[{label} | {output.format_timestamp(start)}]** {replaced}")
    expected = "\n".join(header + new_lines) + "\n"
    entries = [_entry(r) for r in raws]
    with _log_records() as records:
        actual = output.build_markdown(segments, meta, entries)
    assert actual == expected
    assert sorted(_messages(records, logging.INFO)) == sorted(expected_lines)
    with _log_records() as again:
        assert output.build_markdown(segments, meta, glossary=entries) == expected
    assert sorted(_messages(again, logging.INFO)) == sorted(expected_lines)


def test_gl4_replacement_happens_only_after_grouping_into_turns():
    """A name that the chunking split over two segments of the SAME speaker
    hits only in the turn (glossary.md: never per segment)."""
    segments = [
        MergedSegment(0.0, 1.0, 0, "SPEAKER_00", "Berli"),
        MergedSegment(1.0, 2.0, 0, "SPEAKER_00", "Server hier"),
    ]
    meta = {
        "created": "2026-10-06 08:00",
        "modified": "2026-10-06 09:00",
        "meeting_date": "2026-10-06",
        "audio_file": "a.mp3",
        "duration_min": 1,
        "speaker_count": 1,
    }
    entries = [_entry(Raw("Berly-Server", (), "file", 1))]
    # per segment alone nothing hits
    with _log_records() as records:
        assert G.replace("Berli", entries) == "Berli"
        assert G.replace("Server hier", entries) == "Server hier"
    assert records == []
    with _log_records() as records:
        actual = output.build_markdown(segments, meta, entries)
    assert actual.rstrip("\n").endswith("**[SPEAKER_00 | 00:00:00]** Berly-Server hier")
    assert _messages(records, logging.INFO) == [
        "Berli Server → Berly-Server (fuzzy, d=1)"
    ]


# --- Contract of the interface ------------------------------------------------

def test_contract_replace_signature():
    signature = inspect.signature(G.replace)
    names = list(signature.parameters)
    assert names == ["text", "entries", "log", "record"]
    assert signature.parameters["log"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["log"].default is True
    assert signature.parameters["record"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["record"].default is None
    assert signature.parameters["entries"].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        G.replace("a", [], False)


def test_contract_build_markdown_signature():
    signature = inspect.signature(output.build_markdown)
    names = list(signature.parameters)
    assert names == ["segments", "meta", "glossary"]
    glossary = signature.parameters["glossary"]
    assert glossary.default is None
    assert glossary.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD


def test_contract_logger_name():
    assert G.LOGGER == LOGGER


# =============================================================================
# The ``!`` marker per spelling (glossary.md, 2026-10-19) -- GL-12, GL-13
# and GL-1/2/3/4/8/9/10 over the extended candidate set. References fresh
# from glossary.md, never from ``sttich``.
# =============================================================================

RawM = collections.namedtuple("RawM", "name variants source line literal")


def ref_wording(s):
    """glossary.md, "Wording": ``s.lower()``, every run of whitespace
    (``str.isspace()``) to EXACTLY ONE space, whitespace at the edges
    removed. Written character by character, not via ``split``."""
    out = []
    run = False
    for c in s.lower():
        if c.isspace():
            run = True
            continue
        if run and out:
            out.append(" ")
        run = False
        out.append(c)
    return "".join(out)


def ref_candidates_marked(text, raws, min_chars=MIN_CHARS, divisor=DIVISOR,
                          max_diff=MAX_DIFF):
    """Brute force over all windows (1 to n+1 words, n over ALL spellings,
    marked ones counted) x entries x spellings.

    Unmarked: GL-2 via ``ref_match`` from above. Marked (GL-12): exactly when
    ``ref_wording(core) == ref_wording(s)``, distance 0, as anchor length the
    length of the NORMAL FORM of s. Per window and entry the minimum by
    ``(distance, -anchor_length)`` counts (GL-8)."""
    words = ref_words(text)
    out = []
    for raw in raws:
        spellings = list(zip((raw.name, *raw.variants), raw.literal))
        width = max(len(ref_words(s)) for s, _ in spellings) + 1
        for i in range(len(words)):
            for length in range(1, width + 1):
                if i + length > len(words):
                    break
                span = (words[i][0], words[i + length - 1][1])
                window = ref_normalize(text[span[0]:span[1]])
                a, e = ref_core(text, *span)
                core = ref_wording(text[a:e])
                hits = []
                for s, marked in spellings:
                    if marked:
                        d = 0 if core == ref_wording(s) else None
                    else:
                        d = ref_match(window, ref_normalize(s), min_chars,
                                      divisor, length, len(ref_words(s)),
                                      max_diff)
                    if d is not None:
                        hits.append((d, -len(ref_normalize(s))))
                if not hits:
                    continue
                d, minus_length = min(hits)
                out.append(_Candidate(
                    key=(
                        minus_length,                                   # (1)
                        0 if d == 0 else 1,                             # (2)
                        d,                                              # (3)
                        0 if raw.source == "request" else 1,            # (4)
                        raw.line,                                       # (5)
                        i,                                              # (6)
                        length,                                         # (7)
                    ),
                    word_index=i,
                    word_count=length,
                    span=span,
                    name=raw.name,
                    distance=d,
                    ambiguous=False,
                ))
    return out


def ref_run_marked(text, raws, min_chars=MIN_CHARS, divisor=DIVISOR,
                   max_diff=MAX_DIFF):
    """(output, log lines, accepted candidates) with marker."""
    accepted = ref_accept(
        ref_candidates_marked(text, raws, min_chars, divisor, max_diff))
    result, lines = ref_replace(text, accepted)
    return result, lines, accepted


def _entry_m(raw):
    """G.Entry with five fields, always with keyword arguments."""
    return G.Entry(
        name=raw.name,
        variants=tuple(raw.variants),
        source=raw.source,
        line=raw.line,
        literal=tuple(raw.literal),
    )


@contextlib.contextmanager
def _constants(min_chars, divisor, max_diff):
    with _patched(G, "FUZZY_MIN_CHARS", min_chars), \
            _patched(G, "FUZZY_DISTANCE_DIVISOR", divisor), \
            _patched(G, "FUZZY_MAX_LENGTH_DIFF", max_diff):
        yield


def _every_word_has_letters(text):
    """REGION (module docstring): no word with an empty normal form (GL-7)."""
    return all(ref_normalize(text[a:e]) for a, e in ref_words(text))


# --- Generators with marker --------------------------------------------------

NO_PUNCTUATION = LETTERS.replace("ß", "")
# Between two words of a spelling: space, hyphen (two words), period, dash
# and apostrophe (one word, punctuation inside).
INNER = (" ", "-", "  ", ".", "–", "'")
WHITESPACE = (" ", "  ", "\n", "\t", " \n ", " ", " ")
# (FUZZY_MIN_CHARS, FUZZY_DISTANCE_DIVISOR, FUZZY_MAX_LENGTH_DIFF)
st_constants = st.one_of(
    st.just((MIN_CHARS, DIVISOR, MAX_DIFF)),
    st.tuples(st.integers(min_value=1, max_value=12),
              st.integers(min_value=1, max_value=6),
              st.integers(min_value=0, max_value=3)),
    st.just((1, 1, 100)),
)


@st.composite
def st_word_from(draw, alphabet, min_size=3, max_size=8):
    raw = draw(st.text(alphabet=alphabet, min_size=min_size, max_size=max_size))
    return raw.capitalize() if draw(st.booleans()) else raw


@st.composite
def st_spelling(draw, alphabet=LETTERS, edge=True, min_words=1):
    """One to three words with separators from ``INNER``; with ``edge``
    rarely a punctuation mark at the edge (marked never hits such a
    spelling)."""
    words = draw(st.lists(st_word_from(alphabet), min_size=min_words,
                          max_size=max(3, min_words)))
    s = words[0]
    for w in words[1:]:
        s += draw(st.sampled_from(INNER)) + w
    if edge and draw(st.integers(min_value=0, max_value=9)) == 0:
        s = (draw(st.sampled_from(("", "-", "(")))
             + s + draw(st.sampled_from((".", "", ")"))))
    return s


@st.composite
def st_related(draw, s):
    """The same spelling with other separators and other upper/lower case:
    usually the same normal form, a different wording (aiserver,
    AI-Server)."""
    replacement = draw(st.sampled_from(("", " ", "-", "  ")))
    t = s.replace(" ", replacement).replace("-", replacement)
    choice = draw(st.sampled_from(("gleich", "upper", "lower", "capitalize")))
    return t if choice == "gleich" else getattr(t, choice)()


def _case_and_whitespace(draw, s):
    """Wording-faithful distortion: upper/lower per character (only where it
    does not change the wording) and every whitespace character replaced by
    a whitespace run."""
    out = []
    for c in s:
        if c.isspace():
            out.append(draw(st.sampled_from(WHITESPACE)))
        elif len(c.upper()) == 1 and c.upper().lower() == c.lower():
            out.append(c.upper() if draw(st.booleans()) else c.lower())
        else:
            out.append(c)
    return "".join(out)


@st.composite
def st_distorted_marked(draw, s):
    """Keeps the wording (upper/lower, whitespace runs) or distorts freely:
    separators swapped, one word split in the middle (n+1 axis, GL-9), up to
    two edits."""
    if draw(st.sampled_from(("treu", "treu", "frei"))) == "treu":
        return _case_and_whitespace(draw, s)
    if draw(st.booleans()):
        choice = draw(st.sampled_from(("upper", "lower", "swapcase", "capitalize")))
        s = getattr(s, choice)()
    if draw(st.booleans()):
        replacement = draw(st.sampled_from(("", " ", "-", "–", ".")))
        s = s.replace(" ", replacement).replace("-", replacement)
    if len(s) > 1 and draw(st.booleans()):
        position = draw(st.integers(min_value=1, max_value=len(s) - 1))
        s = s[:position] + draw(st.sampled_from((" ", "-"))) + s[position:]
    for _ in range(draw(st.integers(min_value=0, max_value=2))):
        if not s:
            break
        position = draw(st.integers(min_value=0, max_value=len(s) - 1))
        z = draw(st.sampled_from(LETTERS))
        kind = draw(st.sampled_from(("tausch", "weg", "dazu")))
        if kind == "tausch":
            s = s[:position] + z + s[position + 1:]
        elif kind == "weg":
            s = s[:position] + s[position + 1:]
        else:
            s = s[:position] + z + s[position:]
    return s


@st.composite
def st_raws_marked(draw, min_count=0, max_count=3, max_variants=2):
    """Entries with a marker per spelling; ascending, unique lines per
    source. A variant is often related to an earlier spelling of the same
    entry (marked and unmarked with the same normal form in one entry,
    GL-12)."""
    count = draw(st.integers(min_value=min_count, max_value=max_count))
    counter = {"request": 0, "file": 0}
    out = []
    for _ in range(count):
        name = draw(st_spelling())
        variants = []
        for _ in range(draw(st.integers(min_value=0, max_value=max_variants))):
            if draw(st.booleans()):
                base = draw(st.sampled_from([name, *variants]))
                variants.append(draw(st_related(base)))
            else:
                variants.append(draw(st_spelling()))
        literal = tuple(draw(st.booleans()) for _ in range(1 + len(variants)))
        source = draw(st.sampled_from(("request", "file")))
        counter[source] += 1
        out.append(RawM(name, tuple(variants), source, counter[source], literal))
    return out


@st.composite
def st_text_for_marked(draw, raws, max_pieces=6):
    """Noise words and distorted spellings, punctuation at the edges
    (bracket, comma), varying separators; every word carries a letter."""
    spellings = [s for raw in raws for s in (raw.name, *raw.variants)]
    pieces = []
    for _ in range(draw(st.integers(min_value=0, max_value=max_pieces))):
        if spellings and draw(st.booleans()):
            core = draw(st_distorted_marked(draw(st.sampled_from(spellings))))
        else:
            core = draw(st_word(min_size=1, max_size=8))
        pieces.append(
            draw(st.sampled_from(PREFIX)) + core + draw(st.sampled_from(SUFFIX))
        )
    text = pieces[0] if pieces else ""
    for piece in pieces[1:]:
        text += draw(st.sampled_from(SEPARATORS)) + piece
    assume(_every_word_has_letters(text))
    return text


@st.composite
def st_case_marked(draw, max_count=3):
    raws = draw(st_raws_marked(max_count=max_count))
    return draw(st_text_for_marked(raws)), raws


@st.composite
def st_faithful(draw, s):
    return _case_and_whitespace(draw, s)


@st.composite
def st_markdown_case_marked(draw):
    raws = draw(st_raws_marked())
    segments = []
    for i in range(draw(st.integers(min_value=0, max_value=4))):
        text = draw(st_text_for_marked(raws)).replace("\n", " ")
        speaker = draw(st.integers(min_value=0, max_value=2))
        start = 3.0 * i + draw(st.sampled_from((0.0, 0.4, 1.5, 2.6)))
        segments.append(MergedSegment(
            start=start,
            end=start + 1.0,
            speaker=speaker,
            speaker_label=f"SPEAKER_{speaker:02d}",
            text=text,
        ))
    return segments, draw(st_meta()), raws


# --- Wording (glossary.md, "Wording") ----------------------------------------

def test_contract_wording_signature_and_examples():
    assert list(inspect.signature(G.wording).parameters) == ["s"]
    assert G.wording("AI-Server") == "ai-server"
    assert G.wording("ai-server") == "ai-server"
    assert G.wording("AI-SERVER") == "ai-server"
    assert G.wording("AI  Server") == "ai server"
    assert len({G.wording("ai server"), G.wording("ai-server"),
                G.wording("aiserver")}) == 3


@given(st.text())
def test_gl12_wording_against_the_character_rule(s):
    actual = G.wording(s)
    assert actual == ref_wording(s)
    assert G.wording(actual) == actual


# --- GL-12 with GL-2/3/4/8: the reference with marker ------------------------

@given(st_case_marked(), st_constants)
def test_gl12_gl3_gl4_gl8_marked_against_the_reference(case, constants):
    """Every mix of marked and unmarked spellings, every value of the three
    constants: output and log lines as the reference from glossary.md."""
    text, raws = case
    expected, lines, accepted = ref_run_marked(text, raws, *constants)
    for a, b in zip(accepted, accepted[1:]):
        assert a.span[1] <= b.span[0]               # check against the oracle
    entries = [_entry_m(r) for r in raws]
    with _constants(*constants), _log_records() as records:
        actual = G.replace(text, entries)
    assert actual == expected
    assert sorted(_messages(records, logging.INFO)) == sorted(lines)
    assert _messages(records, logging.WARNING) == []
    with _constants(*constants), _log_records() as quiet:
        assert G.replace(text, entries, log=False) == expected
    assert quiet == []


@given(st_case_marked(), st_constants)
def test_gl1_marked_without_a_match_is_the_identity(case, constants):
    text, raws = case
    assume(not ref_run_marked(text, raws, *constants)[2])
    with _constants(*constants), _log_records() as records:
        assert G.replace(text, [_entry_m(r) for r in raws]) == text
    assert records == []


@given(st_markdown_case_marked())
def test_gl1_gl4_build_markdown_with_marker_per_speaker_turn(case):
    segments, meta, raws = case
    turns = output._group_turns(segments)
    header, _ = _split(output.build_markdown(segments, meta), len(turns))
    new_lines = []
    expected_lines = []
    for label, start, text in turns:
        replaced, lines, _ = ref_run_marked(text, raws)
        expected_lines.extend(lines)
        new_lines.append(f"**[{label} | {output.format_timestamp(start)}]** {replaced}")
    expected = "\n".join(header + new_lines) + "\n"
    with _log_records() as records:
        actual = output.build_markdown(segments, meta, [_entry_m(r) for r in raws])
    assert actual == expected
    assert sorted(_messages(records, logging.INFO)) == sorted(expected_lines)


@given(st_raws_marked(min_count=1), st.data())
def test_gl12_constants_have_no_effect_on_marked(raws, data):
    """Only marked spellings: the three constants, set to arbitrary and to
    extreme values, change neither output nor log."""
    raws = [r._replace(literal=(True,) * len(r.literal)) for r in raws]
    text = data.draw(st_text_for_marked(raws))
    expected, lines, _ = ref_run_marked(text, raws)
    entries = [_entry_m(r) for r in raws]
    for constants in ((MIN_CHARS, DIVISOR, MAX_DIFF), (1, 1, 100), (0, 1, 100),
                      (100, 100, 0), data.draw(st_constants)):
        with _constants(*constants), _log_records() as records:
            assert G.replace(text, entries) == expected
        assert sorted(_messages(records, logging.INFO)) == sorted(lines)


# --- GL-12, metamorph ---------------------------------------------------------

@given(st_spelling(alphabet=NO_PUNCTUATION, edge=False), st.data(), st_constants,
       st.sampled_from(PREFIX), st.sampled_from(SUFFIX))
def test_gl12_case_and_whitespace_runs_hit(s, data, constants, prefix, suffix):
    t = data.draw(st_faithful(s))
    assert ref_wording(t) == ref_wording(s)           # check of the construction
    entry = _entry_m(RawM(s, (), "request", 1, (True,)))
    with _constants(*constants), _log_records() as records:
        actual = G.replace(prefix + t + suffix, [entry])
    assert actual == prefix + s + suffix
    assert _messages(records, logging.INFO) == (
        [] if t == s else [f"{t} → {s} (exact, d=0)"]
    )


@given(st_spelling(alphabet=NO_PUNCTUATION, edge=False, min_words=2), st.data(),
       st_constants)
def test_gl12_separator_or_punctuation_inside_lifts_the_match(s, data, constants):
    """Same normal form, different wording: the marked spelling does NOT
    hit; the same spelling unmarked hits exactly (counter-check)."""
    separators = [i for i, c in enumerate(s) if not c.isalpha()]
    inner = [i for i in range(1, len(s)) if s[i - 1].isalpha() and s[i].isalpha()]
    if data.draw(st.booleans()):
        i = data.draw(st.sampled_from(separators))
        t = s[:i] + data.draw(st.sampled_from(("", " ", "-", ".", "–", "'", ","))) + s[i + 1:]
    else:
        i = data.draw(st.sampled_from(inner))
        t = s[:i] + data.draw(st.sampled_from((" ", "-", ".", ",", "'"))) + s[i:]
    assume(ref_wording(t) != ref_wording(s))
    assert ref_normalize(t) == ref_normalize(s)         # check of the construction
    marked = _entry_m(RawM(s, (), "file", 1, (True,)))
    with _constants(*constants), _log_records() as records:
        assert G.replace(t, [marked]) == t
    assert records == []
    unmarked = _entry_m(RawM(s, (), "file", 1, (False,)))
    with _log_records() as records:
        assert G.replace(t, [unmarked]) == s
    assert _messages(records, logging.INFO) == [f"{t} → {s} (exact, d=0)"]


@given(st_word_from(NO_PUNCTUATION, min_size=MIN_CHARS, max_size=12), st.data(),
       st_constants)
def test_gl12_marked_never_hits_fuzzy(s, data, constants):
    """From FUZZY_MIN_CHARS characters, Levenshtein distance 1: marked is no
    match at any value of the constants; unmarked is a fuzzy one."""
    i = data.draw(st.integers(min_value=0, max_value=len(s) - 1))
    c = data.draw(st.sampled_from([b for b in NO_PUNCTUATION if b != s[i].lower()]))
    t = s[:i] + c + s[i + 1:]
    assert ref_levenshtein(ref_normalize(t), ref_normalize(s)) == 1
    with _constants(*constants), _log_records() as records:
        assert G.replace(t, [_entry_m(RawM(s, (), "file", 1, (True,)))]) == t
    assert records == []
    with _log_records() as records:
        assert G.replace(t, [_entry_m(RawM(s, (), "file", 1, (False,)))]) == s
    assert _messages(records, logging.INFO) == [f"{t} → {s} (fuzzy, d=1)"]


# --- GL-12, the examples (glossary.md) ---------------------------------------

HUMAN_EXAMPLE = RawM("aiserver", ("Haiserver", "AI-Server"), "request", 1, (True, False, True))


@pytest.mark.parametrize("text, expected, lines", [
    ("Haiserver", "aiserver", ["Haiserver → aiserver (exact, d=0)"]),
    ("Eaiserver", "aiserver", ["Eaiserver → aiserver (fuzzy, d=1)"]),
    ("AI-Server", "aiserver", ["AI-Server → aiserver (exact, d=0)"]),
    ("Aiserver", "aiserver", ["Aiserver → aiserver (exact, d=0)"]),
    ("(AI-Server),", "(aiserver),", ["AI-Server → aiserver (exact, d=0)"]),
    ("aiserver", "aiserver", []),
    ("AI Server", "AI Server", []),
    ("AI-Servern", "AI-Servern", []),
    ("AI - Server", "AI - Server", []),
])
def test_gl12_human_example(text, expected, lines):
    """``!aiserver = Haiserver, !AI-Server`` (backlog 2026-10-19)."""
    assert ref_run_marked(text, [HUMAN_EXAMPLE])[:2] == (expected, lines)  # check
    with _log_records() as records:
        assert G.replace(text, [_entry_m(HUMAN_EXAMPLE)]) == expected
    assert [(s.levelno, s.getMessage()) for s in records] == [
        (logging.INFO, z) for z in lines
    ]


@pytest.mark.parametrize("text, expected, lines", [
    ("AI Server", "aiserver", ["AI Server → aiserver (exact, d=0)"]),
    ("AI-Server", "aiserver", ["AI-Server → aiserver (exact, d=0)"]),
    ("AI - Server", "aiserver", ["AI - Server → aiserver (exact, d=0)"]),
    ("(AI-Server),", "(aiserver),", ["AI-Server → aiserver (exact, d=0)"]),
    ("Eaiserver", "aiserver", ["Eaiserver → aiserver (fuzzy, d=1)"]),
    ("AI-Servern", "AI-Servern", []),
])
def test_gl13_measured_same_entry_without_exclamation(text, expected, lines):
    """MEASURED 2026-10-19 at the state of the unmarked rule (glossary.md):
    ``aiserver = Haiserver`` -- the behaviour GL-13 keeps without ``!``."""
    raw = Raw("aiserver", ("Haiserver",), "request", 1)
    assert ref_run(text, [raw])[:2] == (expected, lines)              # check
    with _log_records() as records:
        assert G.replace(text, [_entry(raw)]) == expected
    assert _messages(records, logging.INFO) == lines


def test_gl12_punctuation_at_the_edge_of_the_spelling_never_hits():
    """``!Berly.`` and ``!-KI`` are valid and never hit (core rule)."""
    berly = [_entry_m(RawM("Berly.", (), "request", 1, (True,)))]
    ki = [_entry_m(RawM("-KI", (), "request", 1, (True,)))]
    for constants in ((MIN_CHARS, DIVISOR, MAX_DIFF), (1, 1, 100)):
        with _constants(*constants), _log_records() as records:
            assert G.replace("Berly. und (Berly.)", berly) == "Berly. und (Berly.)"
            assert G.replace("Berly", berly) == "Berly"
            assert G.replace("-KI und KI", ki) == "-KI und KI"
        assert records == []


def test_gl12_whitespace_inside_counts_as_one_space():
    entry = [_entry_m(RawM("AI Server", (), "file", 1, (True,)))]
    for text in ("ai  server", "AI\nServer", "AI Server", "Ai \t SERVER"):
        with _log_records() as records:
            assert G.replace(text, entry) == "AI Server"
        assert _messages(records, logging.INFO) == [f"{text} → AI Server (exact, d=0)"]
    for text in ("AI-Server", "AIServer", "AI. Server", "AI Servers"):
        with _log_records() as records:
            assert G.replace(text, entry) == text
        assert records == []


# --- GL-3 and GL-8 with literal match -----------------------------------------

def test_gl3_marked_longer_locks_the_shorter():
    entries = [
        _entry_m(RawM("Berly", (), "file", 1, (False,))),
        _entry_m(RawM("Berly-Server", (), "file", 2, (True,))),
    ]
    with _log_records() as records:
        assert G.replace("berly-server", entries) == "Berly-Server"
    assert _messages(records, logging.INFO) == [
        "berly-server → Berly-Server (exact, d=0)"
    ]
    with _log_records() as records:
        assert G.replace("Berly Server", entries) == "Berly Server"
    assert records == []
    with _log_records() as records:
        assert G.replace("berly server", entries) == "Berly server"
    assert _messages(records, logging.INFO) == ["berly → Berly (exact, d=0)"]


def test_gl3_literal_match_counts_with_the_length_of_its_normal_form():
    """``!AI-Server``: normal form 8, wording 9 characters. An OVERLAPPING
    fuzzy window with normal form 9 beats it by criterion (1) -- with the
    wording length it would be a tie and "exact before fuzzy"."""
    raws = [RawM("AI-Server", (), "request", 1, (True,)),
            RawM("Server abc", (), "file", 1, (False,))]
    assert ref_run_marked("AI-Server abd", raws)[0] == "AI-Server abc"  # check
    with _log_records() as records:
        assert G.replace("AI-Server abd",
                         [_entry_m(r) for r in raws]) == "AI-Server abc"
    assert _messages(records, logging.INFO) == [
        "Server abd → Server abc (fuzzy, d=1)"
    ]


@pytest.mark.parametrize("marked", (False, True))
def test_gl3_exact_beats_a_longer_fuzzy_on_the_same_window(marked):
    """The case from practice: the variant ``BAi-Server`` (9) of another entry
    swallowed the correctly heard ``AI-Server`` (8)."""
    entries = [_entry_m(r) for r in (
        RawM("velto-ai", ("BAi-Server",), "file", 1, (False, False)),
        RawM("aiserver", ("AI-Server",), "file", 2, (False, marked)))]
    assert G.replace("vom AI-Server auf BAi-Server", entries) == \
        "vom aiserver auf velto-ai"


def test_record_gets_every_change_and_nothing_else():
    entries = [_entry(Raw("Photosphäre", (), "file", 1))]
    seen = []
    G.replace("Photosfäre Photosphäre photosphäre", entries, log=False,
              record=lambda *a: seen.append(a))
    assert sorted(seen) == [("Photosfäre", "Photosphäre", 2),
                            ("photosphäre", "Photosphäre", 0)]


def test_gl8_literal_match_is_the_minimum_before_the_longer_fuzzy():
    """An entry hits the same window literally (distance 0) and fuzzily via a
    longer variant (distance 1): the hit anchor is the literal one, so the
    entry keeps the window against a second one that is only similar."""
    raws = [
        RawM("AI-Server", ("AI-Serverx",), "request", 1, (True, False)),
        RawM("AI-Servery", (), "file", 1, (False,)),
    ]
    assert ref_run_marked("AI-Server", raws)[0] == "AI-Server"      # check
    with _log_records() as records:
        assert G.replace("AI-Server", [_entry_m(r) for r in raws]) == "AI-Server"
    assert _messages(records, logging.INFO) == []


# --- GL-9: order of the entries -----------------------------------------------

@given(st_case_marked(), st.data())
def test_gl9_order_of_entries_changes_nothing(case, data):
    text, raws = case
    permuted = data.draw(st.permutations(raws))
    expected, lines, _ = ref_run_marked(text, raws)
    with _log_records() as first:
        a = G.replace(text, [_entry_m(r) for r in raws])
    with _log_records() as second:
        b = G.replace(text, [_entry_m(r) for r in permuted])
    assert a == b == expected
    assert _messages(first, logging.INFO) == _messages(second, logging.INFO)
    assert sorted(_messages(first, logging.INFO)) == sorted(lines)


# --- GL-10: same (source, line) -----------------------------------------------

@st.composite
def st_tie(draw):
    """Two entries with the same (source, line), the same variants and
    markers, only the name different; plus a text."""
    x = draw(st_raws_marked(min_count=1, max_count=1))[0]
    y = x._replace(name=draw(st_spelling()))
    return draw(st_text_for_marked([x, y])), x, y


@given(st_tie())
def test_gl10_at_a_full_tie_the_earlier_entry_wins(case):
    text, x, y = case
    for sequence in ([x, y], [y, x]):
        expected, lines, _ = ref_run_marked(text, sequence)
        with _log_records() as records:
            assert G.replace(text, [_entry_m(r) for r in sequence]) == expected
        assert sorted(_messages(records, logging.INFO)) == sorted(lines)


def test_gl10_examples():
    """Measured 2026-10-06 (unmarked) and the same tie via a marked variant:
    the earlier entry in ``entries`` wins."""
    x = _entry(Raw("Zaaaaaaaaab", (), "file", 1))
    y = _entry(Raw("Zaaaaaaaaac", (), "file", 1))
    with _log_records() as records:
        assert G.replace("zaaaaaaaaad", [y, x]) == "Zaaaaaaaaac"
    assert _messages(records, logging.INFO) == [
        "zaaaaaaaaad → Zaaaaaaaaac (fuzzy, d=1)"
    ]
    with _log_records():
        assert G.replace("zaaaaaaaaad", [x, y]) == "Zaaaaaaaaab"
    alpha = _entry_m(RawM("Alpha", ("AI-Server",), "file", 1, (False, True)))
    beta = _entry_m(RawM("Beta", ("AI-Server",), "file", 1, (False, True)))
    with _log_records() as records:
        assert G.replace("AI-Server", [alpha, beta]) == "Alpha"
    assert _messages(records, logging.INFO) == ["AI-Server → Alpha (exact, d=0)"]
    with _log_records() as records:
        assert G.replace("AI-Server", [beta, alpha]) == "Beta"
    assert _messages(records, logging.INFO) == ["AI-Server → Beta (exact, d=0)"]


# --- GL-13: a ``!`` after the first character or in the text is text ----------

@st.composite
def st_exclamation(draw, s):
    """Maybe a ``!`` at a position AFTER the first character."""
    if not s or not draw(st.booleans()):
        return s
    position = draw(st.integers(min_value=1, max_value=len(s)))
    return s[:position] + "!" + s[position:]


@given(st_raws(), st.data())
def test_gl13_exclamation_in_the_word_and_in_the_text_is_text(raws, data):
    raws = [
        Raw(data.draw(st_exclamation(r.name)),
            tuple(data.draw(st_exclamation(v)) for v in r.variants),
            r.source, r.line)
        for r in raws
    ]
    text = data.draw(st_exclamation(data.draw(st_text_for(raws))))
    assume(_unique_anchors(raws))
    expected, lines, _, ambiguous = ref_run(text, raws)
    assume(not ambiguous)
    with _log_records() as records:
        assert G.replace(text, [_entry(r) for r in raws]) == expected
    assert sorted(_messages(records, logging.INFO)) == sorted(lines)
