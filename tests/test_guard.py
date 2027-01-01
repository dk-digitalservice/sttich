# why: KA-9, KA-10 (candidates.md, "Guard on accept", "Replacements")
"""The guard on accept and the record of replacements."""

import json

import pytest

from sttich import candidates as C
from sttich import glossary as G
from sttich import guard

GLOSSARY = """aiserver = AI-Solver
Velto = Veltar
velto-ai = Velti-AI
"""


def _entries(text=GLOSSARY):
    return G.merge([], G.parse_file(text))


def _new(line):
    return G.parse_file(line)[0]


@pytest.mark.parametrize("line, named", (
    ("velto-ai = BAi-Server", "aiserver"),          # similar to another name
    ("velto-ai = Vel-Tarr", "Veltar"),              # similar to its variant
    ("Whistle = wissel", "wissen"),                 # similar to a word
    ("sttich = City", "city"),                      # is a word
    ("velto-ai = Welto AI, BAi-Server", "aiserver"),    # one of several
))
def test_falsifying_spelling_is_refused_and_names_the_victim(line, named):
    with pytest.raises(guard.Falsifies) as exc:
        guard.check(_entries(), _new(line))
    assert named in str(exc.value)


@pytest.mark.parametrize("line", (
    "velto-ai = !BAi-Server, !Vel-Tarr",    # marked: the deliberate way
    "velto-ai = Welto AI",
    "Ferdium = Pferdium",
    "Claude = Klot",                        # the name itself is a word
))
def test_harmless_or_marked_spelling_passes(line):
    guard.check(_entries(), _new(line))


def test_existing_spellings_are_not_judged_again():
    old = _entries(GLOSSARY + "sttich = City\n")
    guard.check(old, _new("sttich = City, Citich"))


def test_marked_word_is_the_deliberate_way_through():
    guard.check(_entries(GLOSSARY + "sttich\n"), _new("sttich = !City"))


def test_word_list_is_readable_and_has_no_comment():
    words = guard.common_words()
    assert len(words) > 9000 and "wissen" in words
    assert all(w.isalpha() for w in words)


def test_decide_with_guard_is_a_conflict_and_writes_nothing(tmp_path):
    g = tmp_path / "g.txt"
    g.write_text(GLOSSARY, encoding="utf-8")
    box = C.CandidateBox(tmp_path / "k.jsonl", glossary_path=g,
                         guard=guard.check)
    box.report("h", [C.Candidate("BAi-Server", "velto-ai", "", "")], [])
    ids = tuple(r.id for r in box.pending())
    with pytest.raises(C.Conflict, match="aiserver"):
        box.decide(C.Decision(ids, "accept", _new("velto-ai = BAi-Server"), ""))
    assert g.read_text(encoding="utf-8") == GLOSSARY
    assert len(box.pending()) == 1 and box.archive() == []
    box.decide(C.Decision(ids, "accept", _new("velto-ai = !BAi-Server"), ""))
    assert "!BAi-Server" in g.read_text(encoding="utf-8")
    assert box.pending() == []


def test_replacements_count_last_and_current(tmp_path):
    clock = iter((0.0, 60.0, 120.0))
    box = C.CandidateBox(tmp_path / "k.jsonl", clock=lambda: next(clock))
    assert box.replacements([]) == []
    box.record("AI-Solver", "aiserver", 0)
    box.record("AI-Server", "velto-ai", 1)
    box.record("AI-Server", "velto-ai", 1)
    path = C.replacements_path(box.path)
    with open(path, "ab") as f:
        f.write(b'{"ts": "half')
    assert set(json.loads(path.read_bytes().splitlines()[0])) == {
        "ts", "heard", "name", "distance"}
    assert box.replacements(_entries()) == [
        {"heard": "AI-Server", "name": "velto-ai", "count": 2, "distance": 1,
         "last": "1970-01-01T00:02:00+00:00", "current": False},
        {"heard": "AI-Solver", "name": "aiserver", "count": 1, "distance": 0,
         "last": "1970-01-01T00:00:00+00:00", "current": True}]


def test_record_survives_a_write_error(tmp_path, caplog):
    box = C.CandidateBox(tmp_path / "missing" / "k.jsonl")
    box.record("a", "b", 0)
    assert "replacement not recorded" in caplog.text
