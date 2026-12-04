"""Cutting the reference to an excerpt (scripts/tr_eval.py).

``server_eval.py --mode stream --start S --duration D`` measures only an
excerpt; the WER then needs the reference of the same excerpt.
``_read_reference(path, start, end)`` keeps the utterances whose
timestamp lies in ``[start, end)`` -- cut at whole utterances.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from tr_eval import _read_reference  # noqa: E402

REFERENCE = """Audio file
meeting.m4a
Transcript
00:00:02 Speaker 1
Eins zwei.
00:00:59 Speaker 2
Drei.
00:01:00 Speaker 1
Vier fuenf.
00:01:30 Speaker 2
Sechs.
01:00:00 Speaker 1
Sieben.
"""


def _file(tmp_path, text=REFERENCE, encoding="utf-8"):
    path = tmp_path / "ref.txt"
    path.write_bytes(text.encode(encoding))
    return str(path)


def test_without_excerpt_full_text(tmp_path):
    assert _read_reference(_file(tmp_path)) == (
        "Eins zwei. Drei. Vier fuenf. Sechs. Sieben.")


def test_excerpt_cuts_at_whole_utterances(tmp_path):
    path = _file(tmp_path)
    assert _read_reference(path, start=60, end=90) == "Vier fuenf."
    assert _read_reference(path, start=59, end=91) == "Drei. Vier fuenf. Sechs."
    assert _read_reference(path, start=0, end=59) == "Eins zwei."


def test_excerpt_without_end_reaches_the_end(tmp_path):
    assert _read_reference(_file(tmp_path), start=90) == "Sechs. Sieben."


def test_hours_in_timestamp_count(tmp_path):
    assert _read_reference(_file(tmp_path), start=3599, end=3601) == "Sieben."


def test_cp1252_with_excerpt(tmp_path):
    text = "00:00:00 Speaker 1\nGrüße.\n00:00:10 Speaker 2\nSören.\n"
    assert _read_reference(_file(tmp_path, text, "cp1252"), start=5) == "Sören."
