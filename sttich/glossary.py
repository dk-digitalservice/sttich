"""Proper-name glossary, applied as post-processing to the finished text.

Spec: `docs/architecture/glossary.md` — entry and format, merging request and
file, normal form/words/windows/matches, ranking/locking/replacement, the file
in the service, writing the file. This module is pure logic: it imports
NOTHING from `sttich` and nothing beyond the standard library.
"""

import collections
import dataclasses
import itertools
import logging
import os
import threading
import unicodedata
from collections.abc import Callable, Sequence

# Tuning values (glossary.md, "Tuning values"): fuzzy from 6 characters of
# normal form, distance at most len // 4. Read as module attributes on EVERY
# match, never bound as default arguments (same pattern as
# server.STREAM_MAX_AUDIO_SECONDS), so a test can set them and see the effect.
# They were calibrated on real dictations.
FUZZY_MIN_CHARS: int = 6
FUZZY_DISTANCE_DIVISOR: int = 4
# Fuzzy only if the window has AT MOST as many words as the anchor, and with
# at most this much length difference between the normal forms.
# Without both rules "Server" matched aiserver, "Digital" matched AB Digital
# and "die ich" matched sttich (glossary.md, "Numbers at calibration").
FUZZY_MAX_LENGTH_DIFF: int = 1

# Logger name and log format are part of the contract: matches and false
# matches are counted from EXACTLY these lines.
LOGGER = "sttich.glossary"
_log = logging.getLogger(LOGGER)


class GlossaryError(ValueError):
    """Broken input — the WHOLE input is rejected (glossary.md)."""


@dataclasses.dataclass(frozen=True)
class Entry:
    """One correct spelling with its variants and its origin.

    `literal` is the `!` marker per spelling in the order
    `(name, *variants)`; `True` means "literal match only" (glossary.md).
    `name` and `variants` do not carry the `!`.
    """

    name: str
    variants: tuple[str, ...]
    source: str          # "request" | "file"
    line: int            # line or position in the source, from 1
    literal: tuple[bool, ...]


# --- Characters: normal form and edit distance ------------------------------

def normalize(s: str) -> str:
    """`s.lower()`, then every character removed whose Unicode category starts
    with P or Z or for which `str.isspace()` holds (glossary.md).

    No ss/ae transliteration: `Fotosfaehre` against `Photosphaere` is the
    Levenshtein distance's job, not the normal form's.
    """
    return "".join(
        c for c in s.lower()
        if unicodedata.category(c)[0] not in "PZ" and not c.isspace()
    )


def wording(s: str) -> str:
    """Lower case, every run of whitespace collapsed to exactly one space, no
    whitespace at the edges (glossary.md, "Wording"); punctuation and hyphens
    stay."""
    return " ".join(s.lower().split())


def levenshtein(a: str, b: str) -> int:
    """Classic edit distance (insert, delete, substitute cost 1 each)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (0 if ca == cb else 1),
            ))
        previous = current
    return previous[len(b)]


def _is_edge(c: str) -> bool:
    """A character that does not belong to the core at the edge of a span."""
    return unicodedata.category(c)[0] in "PZ" or c.isspace()


def _words(text: str) -> list[tuple[int, int]]:
    """Pieces split at `str.isspace()`, parts split at the ASCII hyphen; per
    word `(start, end)` in the ORIGINAL TEXT (glossary.md, "Words of the
    text")."""
    out = []
    start = None
    for i, c in enumerate(text):
        if c.isspace() or c == "-":
            if start is not None:
                out.append((start, i))
                start = None
        elif start is None:
            start = i
    if start is not None:
        out.append((start, len(text)))
    return out


def _core(text: str, start: int, end: int) -> tuple[int, int]:
    """The span without leading and trailing P, Z and whitespace
    characters — only the core is replaced (glossary.md)."""
    while start < end and _is_edge(text[start]):
        start += 1
    while end > start and _is_edge(text[end - 1]):
        end -= 1
    return start, end


# --- Matching, ranking, locking, replacement --------------------------------

def _match(
    window: str, anchors: list[str], min_chars: int, divisor: int,
    window_words: int = 1, anchor_words: Sequence[int] | None = None,
    max_diff: int | None = None,
) -> tuple[int, int] | None:
    """Best `(distance, -anchor length)` over all anchors, or `None`.

    The LENGTH FILTER comes BEFORE the computation (glossary.md): without it a
    2-hour meeting would need millions of Levenshtein runs. An anchor whose
    normal form is shorter than `min_chars` only matches exactly; fuzzy only if
    the window has at most as many words as the anchor (`anchor_words[i]`) and
    at most `max_diff` characters of length difference.
    """
    out = None
    for i, a in enumerate(anchors):
        if window == a:
            d = 0
        elif len(a) < min_chars:
            continue
        elif anchor_words is not None and window_words > anchor_words[i]:
            continue
        else:
            allowed = len(a) // divisor
            limit = allowed if max_diff is None else min(allowed, max_diff)
            if abs(len(window) - len(a)) > limit:
                continue
            d = levenshtein(window, a)
            if d > allowed:
                continue
        if out is None or (d, -len(a)) < out:
            out = (d, -len(a))
    return out


_Candidate = collections.namedtuple(
    "_Candidate", "key word_index word_count span name distance"
)


def replace(text: str, entries: Sequence[Entry],
            *, log: bool = True,
            record: Callable[[str, str, int], None] | None = None) -> str:
    """The replacement of ONE text (whole dictation, speaker turn, segment).

    Without entries and without matches this is the identity, byte for byte,
    with no log line (GL-1). A marked spelling only matches literally (the
    `wording` of the core), as an exact match with distance 0 and the length
    of ITS normal form; the three constants do not apply to it (glossary.md,
    "Literal"). `record(core, name, distance)` is called per change,
    independent of `log`.
    """
    min_chars = FUZZY_MIN_CHARS
    divisor = FUZZY_DISTANCE_DIVISOR
    max_diff = FUZZY_MAX_LENGTH_DIFF
    words = _words(text)
    # Anchors and window width ONCE per entry, not per window.
    prepared = []
    for e in entries:
        spellings = list(zip((e.name, *e.variants), e.literal))
        prepared.append((
            e,
            [normalize(s) for s, m in spellings if not m],
            [len(_words(s)) for s, m in spellings if not m],
            [(wording(s), -len(normalize(s))) for s, m in spellings if m],
            max(len(_words(s)) for s in (e.name, *e.variants)) + 1,
        ))
    if not prepared or not words:
        return text

    widest = max(width for *_, width in prepared)
    candidates = []
    for i in range(len(words)):
        for length in range(1, min(widest, len(words) - i) + 1):
            span = (words[i][0], words[i + length - 1][1])
            window = normalize(text[span[0]:span[1]])
            core = None  # wording of the core, only computed for marked ones
            for entry, anchors, anchor_words, literal, width in prepared:
                if length > width:
                    continue
                best = _match(window, anchors, min_chars, divisor,
                              length, anchor_words, max_diff)
                if literal:
                    if core is None:
                        start, end = _core(text, *span)
                        core = wording(text[start:end])
                    for form, minus_length in literal:
                        if form == core and (best is None
                                             or (0, minus_length) < best):
                            best = (0, minus_length)
                if best is None:
                    continue
                d, minus_length = best
                candidates.append(_Candidate(
                    key=(
                        minus_length,                            # (1) anchor
                        0 if d == 0 else 1,                      # (2) exact
                        d,                                       # (3) distance
                        0 if entry.source == "request" else 1,   # (4) source
                        entry.line,                              # (5) line
                        i,                                       # (6) position
                        length,                                  # (7) width
                    ),
                    word_index=i,
                    word_count=length,
                    span=span,
                    name=entry.name,
                    distance=d,
                ))

    # Exact beats fuzzy on the SAME window: what is written correctly is never
    # replaced by a longer spelling that is merely similar (glossary.md).
    exact = {(c.word_index, c.word_count)
             for c in candidates if c.distance == 0}
    candidates = [c for c in candidates if c.distance == 0
                  or (c.word_index, c.word_count) not in exact]

    # Accept in ranking order as long as all words are free; then lock them.
    # There is no second pass over the replaced text.
    taken: set[int] = set()
    accepted = []
    for k in sorted(candidates, key=lambda k: k.key):
        positions = range(k.word_index, k.word_index + k.word_count)
        if taken.isdisjoint(positions):
            taken.update(positions)
            accepted.append(k)

    # The output is assembled piece by piece: original text up to the core,
    # then the spelling from the list -- so every byte outside the cores
    # STAYS as it is instead of being checked.
    pieces = []
    cursor = 0
    for k in sorted(accepted, key=lambda k: k.span):
        start, end = _core(text, *k.span)
        pieces.append(text[cursor:start])
        pieces.append(k.name)
        cursor = end
        core = text[start:end]
        if record is not None and core != k.name:
            record(core, k.name, k.distance)
        if log and core != k.name:
            _log.info(
                "%s → %s (%s, d=%d)",
                core, k.name, "exact" if k.distance == 0 else "fuzzy",
                k.distance,
            )
    pieces.append(text[cursor:])
    return "".join(pieces)


# --- File and parameter form, merging ---------------------------------------

def _marker(s: str) -> tuple[str, bool]:
    """A `!` as the FIRST character marks the spelling as literal-only; the
    text is the rest without whitespace at the edges (glossary.md)."""
    s = s.strip()
    if s.startswith("!"):
        return s[1:].strip(), True
    return s, False


def _parse(pieces: list[str], source: str) -> list[Entry]:
    """The ONE grammar of both forms: split at the FIRST `=`, right-hand side
    at `,`; whitespace is dropped. Empty pieces and comments are skipped, but
    the position counts them (from 1). The checks run on the text WITHOUT
    `!` -- empty after the `!` is an empty name or an empty variant.
    """
    out = []
    for position, raw in enumerate(pieces, 1):
        piece = raw.strip()
        if not piece or piece.startswith("#"):
            continue
        name, has_equals, right = piece.partition("=")
        name, name_marked = _marker(name)
        if not name:
            raise GlossaryError(
                f"glossary {source}, entry {position}: empty name")
        if not normalize(name):
            raise GlossaryError(
                f"glossary {source}, entry {position}: name {name!r} has an "
                "empty normal form")
        variants = []
        markers = [name_marked]
        if has_equals:
            for raw_variant in right.split(","):
                variant, marked = _marker(raw_variant)
                if not variant:
                    raise GlossaryError(
                        f"glossary {source}, entry {position}: empty variant")
                variants.append(variant)
                markers.append(marked)
        out.append(Entry(name=name, variants=tuple(variants),
                         source=source, line=position,
                         literal=tuple(markers)))
    return out


def parse_file(text: str) -> list[Entry]:
    """The file form: one line per entry, UTF-8 (source `file`)."""
    return _parse(text.split("\n"), "file")


def parse_param(text: str) -> list[Entry]:
    """The parameter form: `;` separates the entries (source `request`)."""
    return _parse(text.split(";"), "request")


def _warn(entries: list[Entry]) -> None:
    """ONE warning per pair (glossary.md): the same variant normal form under
    two names, or a variant equal to the `name` of ANOTHER entry.

    ONE index normal form -> entry that takes names AND variants; after
    merging, the normal forms within one entry are unique, so "two owners of
    one normal form" means exactly "conflict". Only the normal form is
    compared, never the distance.
    """
    owners: dict[str, list[int]] = {}
    for i, entry in enumerate(entries):
        for form in (entry.name, *entry.variants):
            owners.setdefault(normalize(form), []).append(i)
    pairs = {
        pair
        for positions in owners.values()
        for pair in itertools.combinations(sorted(set(positions)), 2)
    }
    for i, j in sorted(pairs):
        _log.warning(
            "glossary: %r and %r share a normal form (variant or name) — "
            "the ranking decides on the text",
            entries[i].name, entries[j].name,
        )


def merge(request: Sequence[Entry], file: Sequence[Entry]) -> list[Entry]:
    """Request first, then file, each in line order; the same name normal form
    is ONE entry (glossary.md, "Merging").

    The parameter always EXTENDS the file; there is no switch to override it.
    Per group, the pool of all spellings (name before variants); the same
    wording is ONE spelling, marked if any occurrence is marked ("Merging with
    markers"). The first one is the name; an UNMARKED variant is dropped if the
    unmarked name or an earlier unmarked variant has the same normal form.
    Without `!` this is plain deduplication by normal form.
    """
    ordered = (sorted(request, key=lambda e: e.line)
               + sorted(file, key=lambda e: e.line))
    groups: dict[str, list[Entry]] = {}
    for entry in ordered:
        groups.setdefault(normalize(entry.name), []).append(entry)
    out = []
    for key, group in groups.items():
        pool: dict[str, list] = {}
        for entry in group:
            for text, marked in zip((entry.name, *entry.variants),
                                    entry.literal):
                slot = pool.setdefault(wording(text), [text, False])
                slot[1] = slot[1] or marked
        (name, name_marked), *rest = pool.values()
        seen = set() if name_marked else {key}
        variants = []
        markers = [name_marked]
        for text, marked in rest:
            if not marked:
                form = normalize(text)
                if form in seen:
                    continue
                seen.add(form)
            variants.append(text)
            markers.append(marked)
        first = group[0]
        out.append(Entry(name=name, variants=tuple(variants),
                         source=first.source, line=first.line,
                         literal=tuple(markers)))
    _warn(out)
    return out


# --- The file in the service ------------------------------------------------

# "Not present" is itself a stamp.
_MISSING = ("missing",)


def _stat(path: str | os.PathLike) -> os.stat_result:
    """The ONLY stamp access of the module (only `st_mtime_ns`, `st_size`).
    Errors propagate."""
    return os.stat(path)


def _read_text(path: str | os.PathLike) -> str:
    """The ONLY read access to the CONTENT of the file (UTF-8). Errors
    propagate."""
    with open(path, encoding="utf-8") as f:
        return f.read()


class FileGlossary:
    """The service's glossary file: read on construction and afterwards only
    after a changed stamp — no watcher, no thread of its own.

    Checking, reading and switching happen under ONE lock, and `entries()`
    returns a copy: a caller never gets a half-read list.
    """

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._stamp: object = None      # stamp of the last READ ATTEMPT
        self._state = "good"            # so the first error warns ONCE
        self._entries: list[Entry] = []
        self.entries()                  # the warning comes at construction

    def entries(self) -> list[Entry]:
        """The entries of the last good version; at most ONE `_stat` and only
        on a changed stamp ONE `_read_text`."""
        with self._lock:
            try:
                raw = _stat(self.path)
                stamp: object = (raw.st_mtime_ns, raw.st_size)
            except OSError:
                stamp = _MISSING        # _stat raises, nothing is read
            if stamp != self._stamp:
                self._stamp = stamp
                self._reload(stamp)
            return list(self._entries)

    def _reload(self, stamp: object) -> None:
        if stamp is _MISSING:
            self._transition("missing", "missing")
            return
        try:
            entries = parse_file(_read_text(self.path))
        except (OSError, UnicodeDecodeError, GlossaryError) as error:
            self._transition("broken", error)
            return
        self._state = "good"
        self._entries = entries

    def _transition(self, state: str, reason: object) -> None:
        """EXACTLY ONE warning per state change, not per request — otherwise a
        broken glossary would fill the log with every dictation."""
        if state != self._state:
            _log.warning(
                "glossary file %s: %s — the last good version (%d entries) "
                "stays", self.path, reason, len(self._entries),
            )
        self._state = state


# --- Writing the file (glossary.md, "Writing the file") ---------------------

def entry_line(entry: Entry) -> str:
    """An Entry as a line of the file: `!` per marked spelling, the name, only
    with variants ` = ` and the variants joined with `, ` (GL-16)."""
    parts = [("!" if marked else "") + text for text, marked
             in zip((entry.name, *entry.variants), entry.literal)]
    if len(parts) == 1:
        return parts[0]
    return parts[0] + " = " + ", ".join(parts[1:])


@dataclasses.dataclass(frozen=True)
class Addition:
    """Result of `add_entry`: the new text, the line as it now stands in it,
    its number (from 1, like `Entry.line`) and whether the text changed."""

    text: str
    line: str
    number: int
    changed: bool


class Collision(GlossaryError):
    """A spelling of `new` already belongs to ANOTHER entry."""


def add_entry(text: str, new: Entry) -> Addition:
    """Add the entry `new` to the text of the file, steps 1 to 6 from
    glossary.md (GL-17): either EXACTLY the line of the entry with the same
    name normal form is replaced by the merge, or a new last line is added;
    every other line stays byte for byte. No file access, no log."""
    old = parse_file(text)                          # 1. GlossaryError propagates
    key = normalize(new.name)
    e = next((x for x in old if normalize(x.name) == key), None)  # 2.
    own = (new.name, *new.variants)
    fresh = {normalize(s) for s in own}             # 3. collision
    if e is not None:
        fresh -= {normalize(s) for s in (e.name, *e.variants)}
    for o in old:
        if normalize(o.name) == key:
            continue
        for s in (o.name, *o.variants):
            if normalize(s) in fresh:
                n = next(x for x in own if normalize(x) == normalize(s))
                raise Collision(
                    f"glossary: spelling \"{n}\" already belongs, as \"{s}\", "
                    f"to entry \"{o.name}\" on line {o.line}")
    if e is None:                                   # 4. and 6.
        r = merge([], [dataclasses.replace(new, source="file", line=1)])[0]
        line = entry_line(r)
        if text and not text.endswith("\n"):
            text += "\n"
        return Addition(text + line + "\n", line, text.count("\n") + 1, True)
    r = merge([], [e, dataclasses.replace(new, source="file",
                                          line=e.line + 1)])[0]  # 4. and 5.
    line = entry_line(r)
    if r == e:
        return Addition(text, line, e.line, False)
    lines = text.split("\n")
    lines[e.line - 1] = line + ("\r" if lines[e.line - 1].endswith("\r") else "")
    return Addition("\n".join(lines), line, e.line, True)
