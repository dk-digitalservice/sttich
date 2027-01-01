"""Guard for new glossary spellings: would one falsify something correct?

Spec: `docs/architecture/candidates.md`, "Guard on accept". Pure logic: imports
only `glossary` from `sttich`, otherwise only the standard library.
"""

import functools
import pathlib
from collections.abc import Sequence

from sttich import glossary

WORDS_FILE = pathlib.Path(__file__).with_name("words_de.txt")
# At most this many examples per spelling in the message.
MAX_EXAMPLES: int = 5


class Falsifies(glossary.GlossaryError):
    """A new spelling would also match another name or an ordinary word."""


@functools.cache
def common_words() -> tuple[str, ...]:
    lines = WORDS_FILE.read_text(encoding="utf-8").splitlines()
    return tuple(w for w in lines if w and not w.startswith("#"))


def _reaches(form: str, words: int, other: str, other_words: int) -> bool:
    return glossary._match(
        other, [form], glossary.FUZZY_MIN_CHARS,
        glossary.FUZZY_DISTANCE_DIVISOR, other_words, [words],
        glossary.FUZZY_MAX_LENGTH_DIFF) is not None


def check(entries: Sequence[glossary.Entry], new: glossary.Entry,
          words: Sequence[str] | None = None) -> None:
    """Raise `Falsifies` if a NEW, UNMARKED spelling of `new` matches a
    spelling of another entry or a common word.

    Marked spellings (`!`) are the deliberate way through: they never match
    fuzzily. Spellings the glossary already has are not judged again.
    """
    key = glossary.normalize(new.name)
    old = [e for e in entries if glossary.normalize(e.name) == key]
    merged = glossary.merge([], [*old, new])[0]
    known = {glossary.normalize(s) for e in old
             for s, marked in zip((e.name, *e.variants), e.literal)
             if not marked}
    spellings = list(zip((merged.name, *merged.variants), merged.literal))
    # Not falsified: the name itself and what a `!` of this entry asks for.
    wanted = {key} | {glossary.normalize(s) for s, marked in spellings if marked}
    fresh = [s for s, marked in spellings
             if not marked and glossary.normalize(s) not in known]
    if not fresh:
        return
    names = [(s, e.name) for e in entries if glossary.normalize(e.name) != key
             for s in (e.name, *e.variants)]
    targets = [(glossary.normalize(s), len(glossary._words(s)),
                f'"{s}" ({name})') for s, name in names]
    targets += [(glossary.normalize(w), 1, f'"{w}"')
                for w in (common_words() if words is None else words)]
    problems = []
    for s in fresh:
        form, count = glossary.normalize(s), len(glossary._words(s))
        hits = [shown for other, other_count, shown in targets
                if other not in wanted
                and _reaches(form, count, other, other_count)]
        if hits:
            more = len(hits) - MAX_EXAMPLES
            problems.append(f'"{s}" would also replace '
                            + ", ".join(hits[:MAX_EXAMPLES])
                            + (f" and {more} more" if more > 0 else ""))
    if problems:
        raise Falsifies(
            "glossary: " + "; ".join(problems)
            + " -- leave the spelling out or mark it literal-only with a"
              " leading !")
