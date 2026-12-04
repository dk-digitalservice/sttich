"""Tests for the pure helpers of spectral diarization.

Embedding extraction and the actual spectral clustering are thin
glue over external models/sklearn -> verified by a real run. Here only the
deterministic functions: windowing, windows->segments, renumbering and
the eigenvalue-gap estimate of the speaker count.
"""

import numpy as np
from pytest import approx

from sttich.diarize import (
    _merge_windows,
    _nme_select,
    _renumber_segments,
    _windows,
)


# --- _windows ----------------------------------------------------------------

def test_window_shorter_region_yields_whole_region():
    assert _windows([(0.0, 1.5)], win=2.0, hop=1.0) == [(0.0, 1.5)]


def test_window_long_region_slides_with_hop():
    wins = _windows([(0.0, 5.0)], win=2.0, hop=1.0)
    assert wins == [(0.0, 2.0), (1.0, 3.0), (2.0, 4.0), (3.0, 5.0)]


def test_window_multiple_regions():
    # Short region as a single window; long ones in hop steps from region start.
    # The 0.5s remainder (12.0-12.5) stays uncovered (not critical for diarization).
    wins = _windows([(0.0, 1.0), (10.0, 12.5)], win=2.0, hop=1.0)
    assert wins == [(0.0, 1.0), (10.0, 12.0)]


def test_window_empty():
    assert _windows([], win=2.0, hop=1.0) == []


# --- _merge_windows ----------------------------------------------------------

def test_merge_consecutive_same_label():
    wins = [(0.0, 2.0), (1.0, 3.0), (3.0, 5.0)]
    labels = [0, 0, 1]
    segs = _merge_windows(wins, labels, hop=1.0)
    assert segs == [(0.0, 3.0, 0), (3.0, 5.0, 1)]


def test_merge_splits_on_time_gap_even_same_label():
    wins = [(0.0, 2.0), (10.0, 12.0)]
    labels = [0, 0]
    segs = _merge_windows(wins, labels, hop=1.0)
    assert segs == [(0.0, 2.0, 0), (10.0, 12.0, 0)]


def test_merge_empty():
    assert _merge_windows([], [], hop=1.0) == []


# --- _renumber_segments ------------------------------------------------------

def test_renumber_by_first_appearance():
    segs = [(0.0, 2.0, 5), (2.0, 4.0, 5), (4.0, 6.0, 2), (6.0, 8.0, 7)]
    out = _renumber_segments(segs)
    assert [s[2] for s in out] == [0, 0, 1, 2]
    # Times remain unchanged
    assert out[0][0] == approx(0.0) and out[3][1] == approx(8.0)


# --- _nme_select: speaker count (eigenvalue gap) -------------------------------------------

def _block_affinity(sizes, intra=0.9, inter=0.1):
    n = sum(sizes)
    A = np.full((n, n), inter)
    i = 0
    for s in sizes:
        A[i : i + s, i : i + s] = intra
        i += s
    np.fill_diagonal(A, 1.0)
    return A


def test_estimate_k_three_blocks():
    assert _nme_select(_block_affinity([4, 4, 4]), max_k=8)[0] == 3


def test_estimate_k_two_blocks():
    assert _nme_select(_block_affinity([5, 5]), max_k=8)[0] == 2


def test_estimate_k_unequal_block_sizes():
    # One dominant block + three small ones — the case where the simple
    # eigenvalue gap fails (it only finds the coarse 2-way split). NME-SC
    # hits 4 because it tunes the affinity neighborhood to the clean structure.
    A = _block_affinity([20, 4, 4, 4], intra=0.9, inter=0.05)
    assert _nme_select(A, max_k=8)[0] == 4
