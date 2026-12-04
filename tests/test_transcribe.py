"""Tests for the pure helper functions of the transcription pipeline.

These functions replace the old VAD micro-fragmentation:
- _segments_from_tokens: splits ONE decode result (large block, full
  context) back into fine segments for speaker assignment based on the
  token pauses. Does not affect text quality.
- _pack_blocks: packs VAD speech regions into blocks as large as possible
  (<= limit), which are decoded one at a time in one piece.
"""

from pytest import approx

from types import SimpleNamespace

import numpy as np
from sttich.transcribe import (
    TranscriptSegment,
    _fw_segments,
    _fw_windows,
    _pack_blocks,
    _segments_from_tokens,
)


# --- _segments_from_tokens ---------------------------------------------------

def test_single_utterance_yields_one_segment():
    # Small gaps (<= threshold) -> everything stays ONE segment.
    tokens = [" Hallo", " Welt"]
    timestamps = [0.0, 0.4]
    durations = [0.2, 0.2]
    segs = _segments_from_tokens(tokens, timestamps, durations, gap_threshold=0.7)
    assert len(segs) == 1
    assert segs[0].text == "Hallo Welt"
    assert segs[0].start == approx(0.0)
    assert segs[0].end == approx(0.6)  # 0.4 + 0.2


def test_large_gap_splits_into_two_segments():
    # Gap 0.4 -> 1.6 = 1.2s > threshold -> two segments.
    tokens = [" Eins", " zwei", " Drei", " vier"]
    timestamps = [0.0, 0.4, 1.6, 2.0]
    durations = [0.2, 0.2, 0.2, 0.2]
    segs = _segments_from_tokens(tokens, timestamps, durations, gap_threshold=0.7)
    assert len(segs) == 2
    assert segs[0].text == "Eins zwei"
    assert segs[0].start == approx(0.0) and segs[0].end == approx(0.6)
    assert segs[1].text == "Drei vier"
    assert segs[1].start == approx(1.6) and segs[1].end == approx(2.2)


def test_offset_is_added_to_global_times():
    tokens = [" Test"]
    timestamps = [0.5]
    durations = [0.3]
    segs = _segments_from_tokens(tokens, timestamps, durations, offset=100.0)
    assert len(segs) == 1
    assert segs[0].start == approx(100.5)
    assert segs[0].end == approx(100.8)


def test_empty_result_yields_no_segments():
    assert _segments_from_tokens([], [], []) == []


# --- _pack_blocks ------------------------------------------------------------

def test_regions_within_limit_form_single_block():
    regions = [(0.0, 5.0), (6.0, 10.0), (11.0, 15.0)]
    blocks = _pack_blocks(regions, max_seconds=180.0)
    assert blocks == [(0.0, 15.0)]


def test_regions_exceeding_limit_split_at_region_boundaries():
    # max 10s: combine (0..4)+(5..8) (span 8); (20..24) would push the span
    # to 24 -> new block. The cut lies in the silence between 8 and 20.
    regions = [(0.0, 4.0), (5.0, 8.0), (20.0, 24.0)]
    blocks = _pack_blocks(regions, max_seconds=10.0)
    assert blocks == [(0.0, 8.0), (20.0, 24.0)]


def test_single_region_is_one_block():
    assert _pack_blocks([(2.0, 7.0)], max_seconds=180.0) == [(2.0, 7.0)]


def test_no_regions_yields_no_blocks():
    assert _pack_blocks([], max_seconds=180.0) == []


# --- faster-whisper: _fw_windows / _fw_segments -----------------------------

SR = 16000


def _word(text, start, end):
    return SimpleNamespace(word=text, start=start, end=end)


def test_fw_windows_short_audio_is_one_window():
    samples = np.ones(10 * SR, dtype=np.float32)
    assert _fw_windows(samples, window_seconds=120.0) == [(0, 10 * SR)]


def test_fw_windows_cut_in_quietest_frame():
    # 30 s of noise with a silence at 17.0..17.3 s; window 20 s, search 5 s
    # -> cut in the silence, not at the fixed boundary at 20 s.
    rng = np.random.default_rng(0)
    samples = rng.uniform(-0.5, 0.5, 30 * SR).astype(np.float32)
    samples[int(17.0 * SR) : int(17.3 * SR)] = 0.0
    windows = _fw_windows(samples, window_seconds=20.0, search_seconds=5.0)
    assert len(windows) == 2
    cut = windows[0][1]
    assert 17.0 * SR <= cut <= 17.3 * SR
    assert windows == [(0, cut), (cut, 30 * SR)]


def test_fw_windows_cover_audio_without_gaps():
    samples = np.random.default_rng(1).uniform(-0.1, 0.1, 400 * SR).astype(np.float32)
    windows = _fw_windows(samples, window_seconds=120.0)
    assert windows[0][0] == 0 and windows[-1][1] == len(samples)
    assert all(a[1] == b[0] for a, b in zip(windows, windows[1:]))
    assert all(e - s <= 120 * SR for s, e in windows)


def test_fw_segments_split_at_word_gaps():
    # A block segment with a pause 101.0 -> 102.5 is split into two
    # segments for speaker assignment.
    seg = SimpleNamespace(
        start=100.0, end=104.0, text=" Hallo zusammen. Ja genau.",
        words=[_word(" Hallo", 100.0, 100.4), _word(" zusammen.", 100.5, 101.0),
               _word(" Ja", 102.5, 102.7), _word(" genau.", 102.8, 103.2)],
    )
    segs = _fw_segments([seg])
    assert [s.text for s in segs] == ["Hallo zusammen.", "Ja genau."]
    assert segs[0].start == approx(100.0) and segs[0].end == approx(101.0)
    assert segs[1].start == approx(102.5) and segs[1].end == approx(103.2)


def test_fw_segments_without_words_keep_segment():
    seg = SimpleNamespace(start=5.0, end=9.0, text=" Nur Text. ", words=None)
    assert _fw_segments([seg]) == [TranscriptSegment(start=5.0, end=9.0, text="Nur Text.")]


def test_fw_segments_add_window_offset():
    # Times are window-local; the window start is added on top.
    seg = SimpleNamespace(start=1.0, end=2.0, text=" Hallo", words=[_word(" Hallo", 1.0, 1.5)])
    segs = _fw_segments([seg], offset=120.0)
    assert segs[0].start == approx(121.0) and segs[0].end == approx(121.5)


def test_fw_segments_drop_empty():
    seg = SimpleNamespace(start=0.0, end=1.0, text="  ", words=[])
    assert _fw_segments([seg]) == []
