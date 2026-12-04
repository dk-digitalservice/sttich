"""Tests for the pure render/format functions of the progress bar.

Only the deterministic, dependency-free functions are tested here. The
IO/TTY parts (``\\r``, ``isatty``) and the callback wiring in
transcribe/diarize are thin glue over external models and are verified by
a real CLI run.
"""

from sttich.progress import format_mmss, format_rtf, render_bar


# --- render_bar --------------------------------------------------------------

def test_render_bar_zero_percent():
    line = render_bar("[1/3] Test", 0, 15)
    assert line == "[1/3] Test  [░░░░░░░░░░░░░░░]  0%  (0/15)"


def test_render_bar_partial_matches_target_optic():
    # 10/15: filled = round(15 * 10/15) = 10; percent = round(66.67) = 67.
    line = render_bar("[2/3] Transkription", 10, 15)
    assert line == "[2/3] Transkription  [██████████░░░░░]  67%  (10/15)"


def test_render_bar_full():
    line = render_bar("[3/3] Diarization", 15, 15)
    assert line == "[3/3] Diarization  [███████████████]  100%  (15/15)"


def test_render_bar_total_zero_is_guarded():
    # No ZeroDivision; shows 0 % and an empty bar.
    line = render_bar("L", 0, 0)
    assert line == "L  [░░░░░░░░░░░░░░░]  0%  (0/0)"


def test_render_bar_clamps_done_above_total():
    # done > total -> clamped to total (equals 100 %).
    line = render_bar("L", 20, 15)
    assert line == "L  [███████████████]  100%  (15/15)"


# --- format_mmss -------------------------------------------------------------

def test_format_mmss_under_a_minute():
    assert format_mmss(57) == "0:57"


def test_format_mmss_multiple_minutes():
    assert format_mmss(723) == "12:03"


def test_format_mmss_zero():
    assert format_mmss(0) == "0:00"


# --- format_rtf --------------------------------------------------------------

def test_format_rtf_fast_uses_integer():
    # 57s of audio in 3.1s -> ~18.4x -> rounded to a whole number.
    assert format_rtf(57, 3.1) == "18× Echtzeit"


def test_format_rtf_slow_uses_german_comma():
    # 10s of audio in 4s -> 2.5x -> German decimal comma.
    assert format_rtf(10, 4) == "2,5× Echtzeit"


def test_format_rtf_zero_elapsed_is_dash():
    assert format_rtf(57, 0) == "—"
