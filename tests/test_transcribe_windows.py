# because: AE-8
"""Tests for the window rule ``transcribe._fw_windows``
(docs/architecture/asr-engine.md, "Windows for long recordings" and "The window
rule, precisely").

AE-8 -- for EVERY input and EVERY window length ``_fw_windows`` returns
gap-free, adjacent windows over the whole array, the first of which starts at
0 and the last of which ends at ``len(samples)``, none longer than
``window_seconds``; if the array is at most ``window_seconds`` long it is
exactly ONE window; and every cut lies in the MIDDLE of the QUIETEST
100-ms frame of the last ``search_seconds`` before the window boundary.

The oracle is a REFERENCE IMPLEMENTATION of the rule (``_reference``), written
NEW here from asr-engine.md and NOT imported from sttich. WHY: AE-4
uses ``_fw_windows`` ITSELF as a reference for the number and length of the
windows and is structurally blind to any error IN IT; the meeting windowing of
BOTH engines depends on it. The reference computes the RMS in pure Python
(``math.fsum``) and shares no line with the windowing under test.

The test sets the frame energy sequence itself: per 100-ms frame ONE amplitude
``k / 1024`` with ``k`` from 1..20 -- so NO exact zeros. WHY, measured
2026-10-02 (asr-engine.md, "Numerical trap"): a frame of exact zeros has
RMS 0; if an error turns ``frames * frames`` into ``frames / frames``
(mutant 41), it becomes ``nan``, and ``np.argmin`` takes the
FIRST ``nan`` -- the cut stays accidentally correct. That is exactly how the
mutant ``tests/test_transcribe.py::test_fw_windows_cut_in_quietest_frame``
survived, whose silence consists of zeros. Without exact zeros the same error
makes every frame equally loud and the cut always the FIRST frame of the
search window -- visible.

That both sides compare bit-exactly the same is intentional and was measured on
2026-10-02: every sample is ``k * 2**-10``, so the sum of squares of a
1600-sample frame is an integer below ``2**24`` and exact in float32;
two different sums of squares differ relatively by more than 1e-6 and
cannot fall onto the same float32. A tie here is therefore a real tie and not
rounding noise -- "at equal RMS the EARLIEST" is testable.

Axes: ``n`` below, exactly at and one sample above the window length; a
search range of one to three frames, with and without a remainder below one
frame (which does not count); a window length that is not a multiple of the
frame; up to four windows; the quietest frame at every position of the search
window; a tie; and a cut after which EXACTLY ``window_seconds`` samples remain
(``test_after_the_cut_exactly_one_window_remains`` -- mutant 18, ``>`` against
``>=``). Mutant 6 (``n <= window`` against ``n < window``) is
equivalent after reading -- for ``n == window`` the loop does not run and
returns the same single window -- and is not chased.

LIMIT of the generator: ``window_seconds >=
search_seconds``, ``search_seconds >= 0.1`` (one frame) and ``len(samples) >=
1``. Below that the window rule of asr-engine.md is silent -- ``lo`` would lie
before the start of the array or the search range would no longer contain a
whole frame.

No model, no network, no thread: ``_fw_windows`` is pure computation on
a numpy array.
"""

import math
from collections import namedtuple

import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st

from sttich import audio
from sttich import transcribe as T

# The numbers of the rule, spelled out instead of imported (asr-engine.md, "The
# window rule, precisely"): 16000 samples per second, 1600 per 100-ms frame.
SR = 16000
F = SR // 10

# Amplitudes as k * 2**-10: never 0, exact in float32, sums of squares exact.
SCALE = 2.0 ** -10
LOUD = 10
QUIET = 1


# --- Tools -------------------------------------------------------------------

def _frame_count(n):
    """How many 100-ms frames an array of ``n`` samples covers (rounded up)."""
    return -(-n // F)


def _signal(amplitudes, n):
    """A float32 array of ``n`` samples: one amplitude per 100-ms frame."""
    values = np.array([k * SCALE for k in amplitudes], dtype=np.float32)
    return np.repeat(values, F)[:n]


def _rms(values):
    """RMS in pure Python -- shares no line with ``_fw_windows``."""
    return math.sqrt(math.fsum(x * x for x in values) / len(values))


def _reference(samples, window_seconds, search_seconds):
    """The window rule from asr-engine.md, written NEW (not from sttich).

    Window ``W = int(window_seconds * 16000)`` samples, search range ``S =
    int(search_seconds * 16000)``, frame ``F = 1600``. If ``n <= W`` the whole
    array is exactly ONE window ``(0, n)``. Otherwise, while ``n - start > W``:
    the search range is ``[lo, start + W)`` with ``lo = start + W - S``, split
    into whole frames from its BEGINNING ``lo`` (a remainder below one frame
    does not count); the quietest frame is the one with the smallest RMS, at
    equal RMS the EARLIEST; the cut is ``lo + i * F + F // 2``, the middle of
    that frame; the window ends at the cut, the next one begins there; the
    remainder is the last window and may be shorter.
    """
    n = len(samples)
    w = int(window_seconds * SR)
    if n <= w:
        return [(0, n)]
    s = int(search_seconds * SR)
    windows = []
    start = 0
    while n - start > w:
        lo = start + w - s
        frames = (start + w - lo) // F
        quietest, smallest = 0, None
        for i in range(frames):
            value = _rms(samples[lo + i * F: lo + (i + 1) * F].tolist())
            if smallest is None or value < smallest:   # "<": the EARLIEST
                quietest, smallest = i, value
        cut = lo + quietest * F + F // 2
        windows.append((start, cut))
        start = cut
    windows.append((start, n))
    return windows


# --- The generator -----------------------------------------------------------

_Case = namedtuple("_Case", "samples window_seconds search_seconds w s")

_AMPLITUDE = st.integers(min_value=1, max_value=20)


@st.composite
def _cases(draw):
    """An energy sequence with its two switches, within the limit."""
    search_frames = draw(st.integers(1, 3))
    search_remainder = draw(st.integers(0, F - 1))          # does not count
    window_extra = draw(st.integers(0, 4))
    window_remainder = draw(st.integers(0, F - 1))          # W not a multiple of F
    search_seconds = (search_frames * F + search_remainder) / SR
    window_seconds = ((search_frames + window_extra) * F + window_remainder) / SR
    w = int(window_seconds * SR)
    s = int(search_seconds * SR)
    assume(w >= s >= F)                                     # limit of the generator
    n = draw(st.one_of(st.just(w), st.just(w + 1), st.just(max(1, w - 1)),
                       st.integers(1, 3 * w + F)))
    amplitudes = draw(st.lists(_AMPLITUDE, min_size=_frame_count(n),
                               max_size=_frame_count(n)))
    return _Case(_signal(amplitudes, n), window_seconds, search_seconds, w, s)


# --- The invariant against the reference implementation ----------------------

@given(case=_cases())
def test_windows_are_those_of_the_window_rule(case):
    """Value for value the same as the newly written rule."""
    assert T._fw_windows(case.samples, case.window_seconds,
                         case.search_seconds) == _reference(
                             case.samples, case.window_seconds,
                             case.search_seconds)


@given(case=_cases())
def test_windows_cover_the_array_without_gaps(case):
    """From 0 to n, adjacent, none longer than the window length."""
    n = len(case.samples)
    windows = T._fw_windows(case.samples, case.window_seconds,
                            case.search_seconds)
    assert windows, "at least one window"
    assert windows[0][0] == 0
    assert windows[-1][1] == n
    for start, end in windows:
        assert isinstance(start, int) and isinstance(end, int)
        assert 0 < end - start <= case.w
    for (_, end), (start, _) in zip(windows, windows[1:]):
        assert end == start
    if n <= case.w:
        assert windows == [(0, n)]
    else:
        assert len(windows) >= 2


@given(case=_cases())
def test_every_cut_lies_in_the_middle_of_the_quietest_frame(case):
    """For every cut: the earliest frame of smallest RMS in the search range."""
    windows = T._fw_windows(case.samples, case.window_seconds,
                            case.search_seconds)
    for start, cut in windows[:-1]:
        lo = start + case.w - case.s
        frames = case.s // F
        values = [_rms(case.samples[lo + i * F: lo + (i + 1) * F].tolist())
                  for i in range(frames)]
        quietest = min(range(frames), key=lambda i: (values[i], i))
        assert cut == lo + quietest * F + F // 2
        assert lo <= cut < start + case.w


# --- The window boundaries, spelled out --------------------------------------

@given(case=_cases())
def test_up_to_the_window_length_the_array_is_one_window(case):
    """``n <= window`` -- the axis ``n == window`` is in the generator."""
    n = len(case.samples)
    assume(n <= case.w)
    assert T._fw_windows(case.samples, case.window_seconds,
                         case.search_seconds) == [(0, n)]


@given(search_frames=st.integers(1, 3), window_extra=st.integers(0, 4),
       i=st.integers(0, 2))
def test_after_the_cut_exactly_one_window_remains(search_frames, window_extra, i):
    """Mutant 18 (``n - start > window`` against ``>=``): if after a
    cut EXACTLY ``window`` samples remain, the remainder is ONE window and is
    not cut again. The expectation here is computed by hand, without the
    reference and without ``_fw_windows``.
    """
    assume(i < search_frames)
    search_seconds = search_frames * F / SR
    window_seconds = (search_frames + window_extra) * F / SR
    w, s = int(window_seconds * SR), int(search_seconds * SR)
    assert (w, s) == ((search_frames + window_extra) * F, search_frames * F)
    lo = w - s                                   # multiple of F: the grid fits
    cut = lo + i * F + F // 2
    n = w + cut                                  # after the cut exactly w
    amplitudes = [LOUD] * _frame_count(n)
    amplitudes[lo // F + i] = QUIET              # exactly this frame wins
    samples = _signal(amplitudes, n)
    assert T._fw_windows(samples, window_seconds, search_seconds) == [
        (0, cut), (cut, n)]
    assert n - cut == w


# --- Examples computed by hand (anchors without any reference) ----------------

# W = int(0.5 * 16000) = 8000, S = int(0.3 * 16000) = 4800, F = 1600.
# The search range of the first window is [3200, 8000) and falls into the
# grid frames 2, 3 and 4; the cut is their middle.
_WINDOW_SECONDS = 0.5
_SEARCH_SECONDS = 0.3

_EXAMPLES = (
    # (amplitudes per frame, n, expected windows, why)
    ([LOUD, LOUD, QUIET, LOUD, LOUD, LOUD, LOUD, LOUD], 12000,
     [(0, 4000), (4000, 12000)],
     "quietest frame is the first of the search window; then exactly W remain"),
    ([LOUD, LOUD, LOUD, LOUD, QUIET, LOUD, LOUD, LOUD], 12000,
     [(0, 7200), (7200, 12000)],
     "quietest frame is the LAST of the search window (mutant 41)"),
    ([LOUD, LOUD, LOUD, QUIET, QUIET, LOUD, LOUD, LOUD], 12000,
     [(0, 5600), (5600, 12000)],
     "tie between two frames -- the EARLIEST wins"),
    ([LOUD] * 5, 8000, [(0, 8000)], "n == W is exactly ONE window"),
    ([LOUD] * 6, 8001, [(0, 4000), (4000, 8001)],
     "n == W + 1 cuts once; all frames equally loud, the earliest"),
    ([LOUD, LOUD, QUIET] + [LOUD] * 10, 20000,
     [(0, 4000), (4000, 8000), (8000, 12000), (12000, 20000)],
     "four windows; the last is exactly W long, the ones before shorter"),
)


def test_examples_by_hand():
    """Six computed cases: the expectation stands there as a number."""
    for amplitudes, n, expected, why in _EXAMPLES:
        samples = _signal(amplitudes, n)
        assert T._fw_windows(samples, _WINDOW_SECONDS,
                             _SEARCH_SECONDS) == expected, why
        assert _reference(samples, _WINDOW_SECONDS,
                          _SEARCH_SECONDS) == expected, why


def test_contract_the_defaults_are_those_of_the_rule():
    """120 s window, 5 s search, 16 kHz -- and the defaults apply."""
    assert T.FW_WINDOW_SECONDS == 120.0
    assert T.FW_CUT_SEARCH_SECONDS == 5.0
    assert audio.TARGET_SAMPLE_RATE == SR
    n = int(T.FW_WINDOW_SECONDS * SR) + 1              # 1 920 001 samples
    amplitudes = [LOUD] * _frame_count(n)
    amplitudes[1190] = QUIET                           # frame 40 of the search range
    samples = _signal(amplitudes, n)
    # lo = 1 920 000 - 80 000 = 1 840 000; cut = lo + 40 * 1600 + 800.
    expected = [(0, 1904800), (1904800, n)]
    assert T._fw_windows(samples) == expected
    assert T._fw_windows(samples, T.FW_WINDOW_SECONDS,
                         T.FW_CUT_SEARCH_SECONDS) == expected
    assert _reference(samples, T.FW_WINDOW_SECONDS,
                      T.FW_CUT_SEARCH_SECONDS) == expected
