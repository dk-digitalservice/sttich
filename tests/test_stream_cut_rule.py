# because: contract docs/architecture/chunking.md cut rule (midpoint of the last confirmed pause)
"""Pins the cut rule itself, not just its invariants.

BS-4 only forbids cutting IN THE MIDDLE OF SPEECH; where exactly in the pause
the cut falls is left open. The chunking.md cut rule is more precise, though:
"in the last pause confirmed by the VAD before the 28 s mark, at its midpoint".
Without this case, "the first pause wins" and "cut at the start of the pause
instead of at its midpoint" stay green — both silently make the blocks
shorter, and B0 (chunk 01-02) then measures a cut rule that nobody decided on.

The mock comes from tests/test_stream_chunker.py: it also checks that the VAD
is used continuously and only through the five allowed points.
"""

import numpy as np

from sttich import audio, stream
from test_stream_chunker import FakeVad

SR = audio.TARGET_SAMPLE_RATE


def _s(seconds):
    return int(seconds * SR)


def test_cut_is_the_midpoint_of_the_last_confirmed_pause():
    # Two confirmed pauses before the 28 s mark: 8-10 s and 18-20 s.
    # Expected is the midpoint of the LAST one, i.e. 19 s -- not 9 s (first
    # pause) and not 18 s (start of the pause).
    recording = (
        0.3 * np.random.default_rng(7).standard_normal(_s(60))
    ).astype(np.float32)
    regions = [(0, _s(8)), (_s(10), _s(18)), (_s(20), _s(25))]
    chunker = stream.Chunker(FakeVad(recording, regions, [0, 0, 0]))

    step = _s(0.1)
    blocks = []
    for start in range(0, len(recording), step):
        blocks.extend(chunker.feed(recording[start:start + step]))

    assert len(blocks) >= 2, "at 60 s of recording, feed() must deliver two blocks"
    assert blocks[0].offset == 0
    assert blocks[1].offset == _s(19), (
        f"cut at {blocks[1].offset}, expected {_s(19)} = midpoint of the last "
        f"confirmed pause (18-20 s); 9 s would be the first pause, 18 s its start"
    )


def test_a_pause_in_which_the_block_already_starts_yields_only_one_cut():
    # Regions 0-8 s, 10-18 s, 20-139 s: continuous speech after two short
    # utterances. The first cut falls at the midpoint of the pause 8-10 s, so
    # the second block already STARTS in that pause -- and up to the next mark
    # the VAD confirms no further one (it reports the pause 18-20 s only when
    # the continuous speech ends).
    # Whoever then halves the REMAINDER of the same pause once more gives away
    # 14 blocks from 0.5 s down to ONE sample while holding back 25 s of audio
    # uncut; chunk 02 would push exactly those blocks through faster-whisper
    # unchanged. No invariant sees that: BS-2/BS-3 stay green, and BS-4 too,
    # since each of these cuts lies in the pause.
    # Expected is therefore the cut at its END (10 s = start of the next
    # speech); each pause yields at most one cut.
    n = _s(139)
    recording = (
        0.3 * np.random.default_rng(11).standard_normal(n)
    ).astype(np.float32)
    regions = [(0, _s(8)), (_s(10), _s(18)), (_s(20), n)]
    chunker = stream.Chunker(FakeVad(recording, regions, [0, 0, 0]))

    step = _s(0.1)
    blocks = []
    for start in range(0, n, step):
        blocks.extend(chunker.feed(recording[start:start + step]))
    blocks.extend(chunker.finish())

    offsets = [b.offset for b in blocks]
    assert offsets[:3] == [0, _s(9), _s(10)], (
        f"offsets {offsets[:3]}, expected 0 / 9 s (midpoint of the pause 8-10 s) / "
        f"10 s (its end) -- 9.5 s would be the midpoint of its remainder"
    )
    assert len(blocks) == 7, (
        f"{len(blocks)} blocks: {[round(len(b.samples) / SR, 4) for b in blocks]}"
    )
    assert min(len(b.samples) for b in blocks) == _s(1), "block shorter than the pause"
