# because: BS-1, BS-2, BS-3, BS-4, BS-5
"""Tests for the Chunker in sttich/stream.py (see docs/architecture/chunking.md).

Property tests for BS-1..BS-5 against a fake VAD, plus contract tests for the
interface and the requester's examples. No model is ever loaded
(docs/architecture/testing.md).

The property tests run at a reduced scale (sample_rate 10..40,
block length 1..5 s, window_size 1..12) so that the generators truly cross
their axes: recording length x amplitude profile x speech regions x
VAD report delay x window size x block length x chunking (whole,
fixed step size, varying sizes, empty chunks). The examples below
run at 16 kHz with the real constants.
"""

import dataclasses
import inspect
from collections import namedtuple

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from sttich import audio, stream, transcribe

SR = audio.TARGET_SAMPLE_RATE


# --- Fake for the sherpa VAD -------------------------------------------------

class _SileroConfig:
    def __init__(self, window_size):
        self.window_size = window_size


class _VadConfig:
    def __init__(self, window_size):
        self.silero_vad = _SileroConfig(window_size)


class _SpeechSegment:
    """Like sherpa's SpeechSegment: absolute start in the stream, samples of the region."""

    def __init__(self, start, samples):
        self.start = start
        self.samples = samples


class FakeVad:
    """Fake for sherpa's VoiceActivityDetector with predefined regions.

    Guarantees like sherpa: regions arrive in stream order,
    are disjoint, and a region is only reported after its end
    has been fed -- here additionally delayed by ``delays[i]`` samples,
    so that the report delay is its own generator axis.

    The fake also checks usage: exactly ``window_size`` float32 samples
    per call, contiguous and exactly once over the recording, and nothing
    beyond the five allowed points of the interface. ``calls``/``fed`` are
    test bookkeeping, not part of the interface.
    """

    def __init__(self, recording, regions=(), delays=None, window_size=512):
        self.config = _VadConfig(window_size)
        self.calls = 0
        self.fed = 0
        self._recording = recording
        self._regions = [(int(a), int(b)) for a, b in regions]
        self._delays = list(delays) if delays is not None else [0] * len(self._regions)
        assert len(self._delays) == len(self._regions)
        pos = 0
        for start, end in self._regions:
            assert pos <= start < end, "Fake: regions sorted and disjoint"
            pos = end
        self._next = 0
        self._queue = []

    def accept_waveform(self, samples):
        window = self.config.silero_vad.window_size
        assert isinstance(samples, np.ndarray), "VAD does not receive an np.ndarray"
        assert samples.dtype == np.float32, f"VAD receives {samples.dtype}, not float32"
        assert len(samples) == window, (
            f"VAD receives {len(samples)} samples instead of exactly window_size={window}"
        )
        assert self.fed + window <= len(self._recording), (
            "VAD is fed beyond the end of the recording"
        )
        assert np.array_equal(samples, self._recording[self.fed:self.fed + window]), (
            f"VAD is not fed contiguously (expected samples from {self.fed})"
        )
        self.fed += window
        self.calls += 1
        while self._next < len(self._regions):
            start, end = self._regions[self._next]
            if end + self._delays[self._next] > self.fed:
                break
            self._queue.append(_SpeechSegment(start, self._recording[start:end]))
            self._next += 1

    def empty(self):
        return not self._queue

    @property
    def front(self):
        return self._queue[0]

    def pop(self):
        self._queue.pop(0)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise AssertionError(
            f"Chunker uses vad.{name}; only config.silero_vad."
            "window_size, accept_waveform, empty, front, pop are allowed"
        )


# --- Driver ------------------------------------------------------------------

Result = namedtuple("Result", "blocks emitted rest total vad")


def drive(scenario, lengths):
    """Feeds the recording in chunks of ``lengths`` and records everything.

    ``emitted`` holds for each block from feed() the total fed length BEFORE
    and AFTER the call that produced it (BS-5).
    """
    assert sum(lengths) == len(scenario.recording)
    vad = FakeVad(
        scenario.recording, scenario.regions, scenario.delays,
        window_size=scenario.window_size,
    )
    chunker = stream.Chunker(
        vad, block_seconds=scenario.block_seconds, sample_rate=scenario.sample_rate,
    )
    blocks = []
    emitted = []
    fed = 0
    for length in lengths:
        before = fed
        fed += length
        out = chunker.feed(scenario.recording[before:fed])
        assert isinstance(out, list), "feed() does not return a list"
        for block in out:
            emitted.append((block, before, fed))
        blocks.extend(out)
    rest = chunker.finish()
    assert isinstance(rest, list), "finish() does not return a list"
    assert len(rest) <= 1, "finish() yields at most one block"
    blocks.extend(rest)
    assert chunker.finish() == [], "second finish() must return an empty list"
    return Result(blocks, emitted, rest, fed, vad)


# --- Generators --------------------------------------------------------------

_AMPS = (0.0, 1e-4, 0.005, 0.05, 0.4, 1.0)


def _build_recording(amps, n, frame):
    """Recording from 100-ms frames of varying amplitude.

    Each frame has exactly its amplitude as RMS (alternating +a/-a), so that
    the emergency cut (quietest 100-ms frame) has something to distinguish.
    """
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    shape = np.ones(frame, dtype=np.float32)
    shape[1::2] = -1.0
    parts = [np.float32(amps[i % len(amps)]) * shape for i in range(n // frame + 1)]
    return np.concatenate(parts)[:n].astype(np.float32)


@st.composite
def _region_plan(draw, n, span):
    """Speech regions (absolute samples) plus report delay per region.

    Crosses: no regions, adjacent regions (pause 0), pauses, regions
    beyond the end (never reported: ongoing speech) and report delay.
    """
    plan = draw(st.lists(
        st.tuples(
            # Gap before: 0 = adjacent, otherwise short relative to block length,
            # so that several regions and pauses can lie before a mark.
            st.integers(min_value=0, max_value=max(1, span // 2)),
            # Speech length: usually shorter than one block, sometimes longer
            # (continuous speech beyond the mark).
            st.one_of(st.integers(min_value=1, max_value=span),
                      st.integers(min_value=1, max_value=2 * span)),
            # Report delay, three branches: confirmed immediately, somewhere in
            # between, and only reported long after the mark -- the latter is
            # the case where behind the last reported region there is ongoing,
            # not yet reported speech (no confirmed pause there).
            st.one_of(st.integers(min_value=0, max_value=max(1, span // 8)),
                      st.integers(min_value=0, max_value=span),
                      st.integers(min_value=span, max_value=4 * span)),
        ),
        max_size=8,
    ))
    regions = []
    delays = []
    pos = 0
    for gap, length, delay in plan:
        start = pos + gap
        if start > n:
            break
        regions.append((start, start + length))
        delays.append(delay)
        pos = start + length
    return regions, delays


@st.composite
def _chunking(draw, n):
    """Decomposition of the recording into feed chunks; sum is always n."""
    mode = draw(st.integers(min_value=0, max_value=2))
    if mode == 0:
        lengths = [n]
    elif mode == 1:
        # Step size 1 deliberately frequent: only then does a chunk boundary
        # lie on EVERY position, also exactly one sample before a mark (BS-5).
        step = draw(st.one_of(st.just(1), st.integers(min_value=1, max_value=max(1, n))))
        lengths = [step] * (n // step)
        if n % step:
            lengths.append(n % step)
    else:
        lengths = []
        rest = n
        for size in draw(st.lists(
            st.integers(min_value=0, max_value=max(1, n)), min_size=1, max_size=24,
        )):
            take = min(size, rest)
            lengths.append(take)
            rest -= take
        if rest:
            lengths.append(rest)
    if draw(st.booleans()):
        lengths = [0] + lengths + [0]   # Contract: feed() also accepts 0 samples
    return lengths


class Scenario:
    def __init__(self, recording, amps, regions, delays, window_size,
                 block_seconds, sample_rate, lengths, other_lengths):
        self.recording = recording
        self.amps = amps
        self.regions = regions
        self.delays = delays
        self.window_size = window_size
        self.block_seconds = block_seconds
        self.sample_rate = sample_rate
        self.block_samples = int(round(block_seconds * sample_rate))
        self.lengths = lengths
        self.other_lengths = other_lengths

    def __repr__(self):
        return (
            f"Scenario(n={len(self.recording)}, sample_rate={self.sample_rate}, "
            f"block_seconds={self.block_seconds}, window_size={self.window_size}, "
            f"amps={self.amps}, regions={self.regions}, delays={self.delays}, "
            f"lengths={self.lengths}, other_lengths={self.other_lengths})"
        )


@st.composite
def _scenario(draw):
    sample_rate = draw(st.integers(min_value=10, max_value=40))
    block_seconds = float(draw(st.integers(min_value=1, max_value=5)))
    block_samples = int(block_seconds) * sample_rate
    window_size = draw(st.integers(min_value=1, max_value=12))
    n = draw(st.integers(min_value=0, max_value=3 * block_samples))
    amps = draw(st.lists(st.sampled_from(_AMPS), min_size=1, max_size=12))
    recording = _build_recording(amps, n, max(1, sample_rate // 10))
    regions, delays = draw(_region_plan(n, block_samples))
    return Scenario(
        recording, amps, regions, delays, window_size, block_seconds, sample_rate,
        draw(_chunking(n)), draw(_chunking(n)),
    )


def _confirmed_pauses(scenario, mark):
    """Pauses that are inevitably confirmed up to the mark (oracle for BS-4).

    A region is reported as soon as its end plus report delay has been fed;
    the VAD is always at a multiple of window_size, so everything up to
    ``mark - window_size`` is safely reported before the mark is decided.
    Confirmed is thus the gap BEFORE the first reported region and the
    gap BETWEEN two reported regions -- not the piece after the
    last: there may be ongoing, not yet reported speech.
    """
    horizon = mark - scenario.window_size
    reported = []
    for (start, end), delay in zip(scenario.regions, scenario.delays):
        if end + delay > horizon:
            break                       # Stream order: nothing comes after
        reported.append((start, end))
    pauses = []
    if reported and reported[0][0] > 0:
        pauses.append((0, reported[0][0]))
    for (_, end), (start, _) in zip(reported, reported[1:]):
        if end < start:
            pauses.append((end, start))
    return pauses


# --- BS-1: chunking does not change the block sequence (metamorphic) --------

@given(_scenario())
def test_bs1_block_sequence_does_not_depend_on_chunking(scenario):
    whole = drive(scenario, [len(scenario.recording)])
    for lengths in (scenario.lengths, scenario.other_lengths):
        got = drive(scenario, lengths)
        assert len(got.blocks) == len(whole.blocks), (
            f"{len(got.blocks)} blocks with {lengths}, "
            f"{len(whole.blocks)} in one piece"
        )
        for want, have in zip(whole.blocks, got.blocks):
            assert want.offset == have.offset
            assert np.array_equal(want.samples, have.samples)


# --- BS-2: the blocks tile the recording without gaps (reference: identity) --

@given(_scenario())
def test_bs2_blocks_and_rest_give_the_recording(scenario):
    result = drive(scenario, scenario.lengths)
    joined = (
        np.concatenate([b.samples for b in result.blocks]) if result.blocks
        else np.zeros(0, dtype=np.float32)
    )
    assert np.array_equal(joined, scenario.recording), "blocks != recording"
    pos = 0
    for block in result.blocks:
        assert len(block.samples) > 0, "a block of length 0 tiles nothing"
        assert block.offset == pos, "offset is not the sum of the lengths before"
        pos += len(block.samples)
    assert pos == len(scenario.recording)


# --- BS-3: no block is longer than BLOCK_SECONDS (state predicate) ----------

@given(_scenario())
def test_bs3_no_block_longer_than_the_block_length(scenario):
    result = drive(scenario, scenario.lengths)
    for block in result.blocks:
        assert len(block.samples) <= scenario.block_samples, (
            f"Block at {block.offset} has {len(block.samples)} samples, "
            f"allowed are {scenario.block_samples}"
        )


# --- BS-4: cutting happens in a confirmed pause, never in speech ------------

@given(_scenario())
def test_bs4_cut_lies_in_a_confirmed_pause(scenario):
    result = drive(scenario, scenario.lengths)
    for previous, following in zip(result.blocks, result.blocks[1:]):
        mark = previous.offset + scenario.block_samples
        cut = following.offset
        usable = [
            (lo, hi) for lo, hi in _confirmed_pauses(scenario, mark)
            if max(lo, previous.offset + 1) <= min(hi, mark)
        ]
        if not usable:
            continue                    # no confirmed stop: emergency cut
        for start, end in scenario.regions:
            assert not start < cut < end, (
                f"Cut {cut} lies in the middle of speech region {(start, end)}; "
                f"confirmed pauses before the mark {mark}: {usable}"
            )


# --- BS-5: a block comes as soon as the mark is reached ---------------------

@given(_scenario())
def test_bs5_block_comes_at_the_mark_and_not_only_at_finish(scenario):
    result = drive(scenario, scenario.lengths)
    for block, before, after in result.emitted:
        mark = block.offset + scenario.block_samples
        assert mark <= after, (
            f"Block at {block.offset} came too late: only at {after} fed "
            f"samples, it was due at {mark}"
        )
        assert before < mark, (
            f"Block at {block.offset} came too early: already at {after} fed "
            f"samples, it was not due until {mark}"
        )
    from_feed = [b.offset for b, _, _ in result.emitted]
    every = [b.offset for b in result.blocks]
    assert from_feed == every[:len(from_feed)]
    assert len(every) - len(from_feed) <= 1, "only the rest may come from finish()"
    if result.rest:
        mark = result.rest[0].offset + scenario.block_samples
        assert result.total < mark, (
            "finish() yields a block that was already due at feed()"
        )


# --- Contract ----------------------------------------------------------------

def test_contract_module_constants():
    assert stream.BLOCK_SECONDS == 28.0
    assert stream.CUT_SEARCH_SECONDS == transcribe.FW_CUT_SEARCH_SECONDS
    assert stream.CUT_SEARCH_SECONDS == 5.0


def test_contract_block_is_a_frozen_dataclass():
    assert dataclasses.is_dataclass(stream.Block)
    assert [f.name for f in dataclasses.fields(stream.Block)] == ["offset", "samples"]
    block = stream.Block(offset=3, samples=np.zeros(2, dtype=np.float32))
    with pytest.raises(dataclasses.FrozenInstanceError):
        block.offset = 4


def test_contract_signatures():
    parameters = inspect.signature(stream.Chunker.__init__).parameters
    assert list(parameters) == ["self", "vad", "block_seconds", "sample_rate"]
    assert parameters["vad"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    for name, default in (
        ("block_seconds", stream.BLOCK_SECONDS), ("sample_rate", audio.TARGET_SAMPLE_RATE),
    ):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default == default
    build = inspect.signature(stream.build_vad).parameters
    assert list(build) == ["vad_model", "num_threads"]
    assert build["num_threads"].default == 1


def test_contract_feed_and_finish_and_only_the_allowed_vad_interface():
    recording = _build_recording((0.0, 0.5, 0.1), 700, 10)
    vad = FakeVad(recording, [(40, 120), (300, 480)], [0, 0], window_size=8)
    chunker = stream.Chunker(vad, block_seconds=10.0, sample_rate=20)
    assert chunker.feed(np.zeros(0, dtype=np.float32)) == []
    blocks = []
    for start in range(0, len(recording), 137):
        blocks.extend(chunker.feed(recording[start:start + 137]))
    assert blocks, (
        "with a 35 s recording and 10 s blocks, feed() must yield blocks"
    )
    blocks.extend(chunker.finish())
    for block in blocks:
        assert isinstance(block, stream.Block)
        assert isinstance(block.offset, int)
        assert isinstance(block.samples, np.ndarray)
        assert block.samples.dtype == np.float32
        assert block.samples.ndim == 1
    assert vad.calls > 0, "the VAD is not running"
    assert chunker.finish() == []


# --- Requester examples -------------------------------------------------------

def _seconds(value):
    return int(value * SR)


def _speech(n, seed, amplitude=0.3):
    """Deterministic noise as a placeholder for speech."""
    return (amplitude * np.random.default_rng(seed).standard_normal(n)).astype(np.float32)


@st.composite
def _coarse_chunking(draw, n):
    """Chunks of varying size at 16 kHz (sum n), also empty chunks."""
    lengths = []
    rest = n
    for size in draw(st.lists(
        st.integers(min_value=0, max_value=8000), min_size=1, max_size=60,
    )):
        take = min(size, rest)
        lengths.append(take)
        rest -= take
    if rest:
        lengths.append(rest)
    return lengths


@given(_coarse_chunking(_seconds(10)))
def test_example_short_recording_comes_whole_from_finish(lengths):
    # "Recording shorter than BLOCK_SECONDS (10 s), fed in arbitrary chunks:
    #  feed() never yields a block, finish() yields exactly one
    #  block with offset 0 and all 10 s."
    recording = _speech(_seconds(10), seed=1)
    vad = FakeVad(recording, [(_seconds(0.5), _seconds(4.0))], [0])
    chunker = stream.Chunker(vad)
    fed = 0
    for length in lengths:
        chunk = recording[fed:fed + length]
        fed += length
        assert chunker.feed(chunk) == [], "feed() must not yield a block here"
    blocks = chunker.finish()
    assert len(blocks) == 1
    assert blocks[0].offset == 0
    assert np.array_equal(blocks[0].samples, recording)


def _example_regions(limit):
    plan = [(0.5, 5.0), (6.0, 12.0), (13.0, 26.5), (27.2, 40.0), (41.0, 55.0),
            (56.0, 70.0)]
    return [(_seconds(a), _seconds(b)) for a, b in plan if _seconds(b) <= limit]


def test_example_70s_in_100ms_chunks():
    # "Recording 70 s, fed in 100-ms chunks: the first block is available
    #  as soon as 28 s have been fed -- before finish(); at the end all blocks
    #  plus the rest tile the 70 s without gaps, offset(n) is the sum of the
    #  block lengths before."
    n = _seconds(70)
    recording = _speech(n, seed=2)
    regions = _example_regions(n)
    scenario = Scenario(recording, (), regions, [0] * len(regions), 512, 28.0, SR,
                        [_seconds(0.1)] * 700, None)
    result = drive(scenario, scenario.lengths)
    assert result.emitted, "without a feed() block the GPU does not compute in parallel"
    first, before, after = result.emitted[0]
    assert first.offset == 0
    assert (before, after) == (_seconds(27.9), _seconds(28.0))
    pos = 0
    for block in result.blocks:
        assert block.offset == pos
        pos += len(block.samples)
    assert pos == n
    assert np.array_equal(np.concatenate([b.samples for b in result.blocks]), recording)


def test_example_cut_avoids_the_reported_speech_regions():
    # "Recording 60 s, the fake reports speech regions 0-10 s, 12-26 s,
    #  27-40 s, 42-60 s: the cut of the first block lies in none of these
    #  regions and at most at 28 s."
    n = _seconds(60)
    recording = _speech(n, seed=3)
    regions = [(_seconds(a), _seconds(b))
               for a, b in [(0, 10), (12, 26), (27, 40), (42, 60)]]
    scenario = Scenario(recording, (), regions, [0] * len(regions), 512, 28.0, SR,
                        [_seconds(0.1)] * 600, None)
    result = drive(scenario, scenario.lengths)
    assert len(result.blocks) >= 2
    cut = result.blocks[1].offset
    assert cut <= _seconds(28)
    for start, end in regions:
        assert not start < cut < end, f"Cut {cut} lies in region {start}-{end}"


def test_example_continuous_speech_cuts_in_the_quietest_frame():
    # "Recording 60 s, the fake reports no finished region up to the 28 s mark
    #  (continuous speech over 28 s): the first block ends in the quietest
    #  100-ms frame of the last 5 s before the mark, i.e. between 23 s and 28 s."
    n = _seconds(60)
    recording = _speech(n, seed=4)
    quiet = _seconds(25.0)                       # only silent frame
    recording[quiet:quiet + SR // 10] = 0.0
    scenario = Scenario(recording, (), [(0, _seconds(35))], [0], 512, 28.0, SR,
                        [_seconds(0.1)] * 600, None)
    result = drive(scenario, scenario.lengths)
    assert len(result.blocks) >= 2
    cut = result.blocks[1].offset
    assert _seconds(23) <= cut <= _seconds(28)
    assert quiet <= cut < quiet + SR // 10, "Cut not in the quietest frame"
    # Differential against the existing computation of the same emergency cut.
    assert cut == transcribe._fw_windows(recording, window_seconds=28.0)[0][1]


def test_example_same_block_sequence_for_every_chunking():
    # "Same recording and same fake, once fed in one piece,
    #  once in 100-ms chunks, once in chunks of varying size (1
    #  sample to 5 s): same block sequence, same offsets, same samples."
    n = _seconds(60)
    recording = _speech(n, seed=5)
    regions = _example_regions(n)
    scenario = Scenario(recording, (), regions, [0] * len(regions), 512, 28.0, SR,
                        [n], None)
    rng = np.random.default_rng(6)
    varied = []
    while sum(varied) < n:
        varied.append(min(int(rng.integers(1, _seconds(5) + 1)), n - sum(varied)))
    whole = drive(scenario, [n])
    for lengths in ([_seconds(0.1)] * 600, varied):
        got = drive(scenario, lengths)
        assert len(got.blocks) == len(whole.blocks)
        for want, have in zip(whole.blocks, got.blocks):
            assert want.offset == have.offset
            assert np.array_equal(want.samples, have.samples)


def test_example_no_input():
    # "No input (feed() never called or only with empty arrays): finish()
    #  yields an empty list."
    empty = np.zeros(0, dtype=np.float32)
    assert stream.Chunker(FakeVad(empty)).finish() == []
    chunker = stream.Chunker(FakeVad(empty))
    for _ in range(3):
        assert chunker.feed(empty) == []
    assert chunker.finish() == []
