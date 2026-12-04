"""Tests for the CLI's thread logic (default threads + parallel split)."""

from unittest.mock import patch

from sttich.cli import _default_threads, _parallel_split


# --- _parallel_split ---------------------------------------------------------

def test_parallel_split_reserves_two_for_diarization():
    # Diarization gets a fixed 2 threads, transcription the rest.
    assert _parallel_split(12) == (10, 2)
    assert _parallel_split(8) == (6, 2)
    assert _parallel_split(4) == (2, 2)


def test_parallel_split_small_thread_counts_stay_sane():
    # With <=2 threads, diarization gets only 1, no overbooking.
    assert _parallel_split(3) == (1, 2)
    assert _parallel_split(2) == (1, 1)
    assert _parallel_split(1) == (1, 1)


# --- _default_threads --------------------------------------------------------

def test_default_threads_uses_80_percent():
    with patch("sttich.cli.os.cpu_count", return_value=10):
        assert _default_threads() == 8  # int(10 * 0.8)


def test_default_threads_caps_at_12():
    with patch("sttich.cli.os.cpu_count", return_value=20):
        assert _default_threads() == 12  # int(20 * 0.8) = 16 -> cap 12


def test_default_threads_floor_is_one():
    with patch("sttich.cli.os.cpu_count", return_value=1):
        assert _default_threads() == 1  # int(0.8) = 0 -> max(1, ...)


def test_default_threads_handles_unknown_cpu_count():
    with patch("sttich.cli.os.cpu_count", return_value=None):
        assert _default_threads() == 3  # fallback 4 -> int(4 * 0.8)
