# weil: SS-1, SS-2, SS-3, SS-4
"""Tests for StreamSession in sttich/stream.py (docs/architecture/chunking.md).

Property tests for SS-1..SS-4 against two fakes -- the chunker's VAD and
the GPU queue -- plus contract tests for the public interface and the
requester's examples. No model is ever loaded and nothing is ever decoded
(docs/architecture/testing.md).

Oracle: the chunker from the original implementation is proven
(BS-1..BS-5), so it serves as the reference implementation here. Each
property feeds the same recording a second time directly through a fresh
chunker and compares the session's result against it: the block sequence
(SS-4), the block results with offset (SS-1), independence from splitting
(SS-2), and what remains in the queue after an abort (SS-3).

The property tests run at reduced scale (sample_rate 10..40,
block length 1..5 s, window_size 1..12), so the generators truly cross
their axes: recording length x loudness profile x speech regions x
VAD reporting delay x window size x block length x sample rate x byte
splitting (whole piece, fixed and varying sizes, empty pieces, boundaries
mid-sample) x half sample at body end x queue completion order x abort
time x already-started blocks. The examples below run at 16 kHz with the
real constants.
"""

import hashlib
import inspect
import random
import struct
from collections import namedtuple
from concurrent.futures import CancelledError

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from sttich import audio, stream, transcribe

SR = audio.TARGET_SAMPLE_RATE


# --- Fake of the sherpa VAD -------------------------------------------------

class _SileroConfig:
    def __init__(self, window_size):
        self.window_size = window_size


class _VadConfig:
    def __init__(self, window_size):
        self.silero_vad = _SileroConfig(window_size)


class _SpeechSegment:
    """Like sherpas SpeechSegment: absolute start in the stream, samples of the region."""

    def __init__(self, start, samples):
        self.start = start
        self.samples = samples


class FakeVad:
    """Fake of sherpa's VoiceActivityDetector with prescribed regions.

    Exactly the five points of the interface (docs/architecture/chunking.md),
    with the same guarantees as sherpa: regions arrive in stream order, are
    disjoint, and a region is only reported after its end has been fed --
    here additionally delayed by ``delays[i]`` samples. What the chunker
    does with it is checked by its own tests; here it is only a prop so the
    block sequence does not depend on a model.
    """

    def __init__(self, recording, regions=(), delays=None, window_size=512):
        self.config = _VadConfig(window_size)
        self.fed = 0
        self._recording = recording
        self._regions = [(int(a), int(b)) for a, b in regions]
        self._delays = list(delays) if delays is not None else [0] * len(self._regions)
        assert len(self._delays) == len(self._regions)
        self._next = 0
        self._queue = []

    def accept_waveform(self, samples):
        window = self.config.silero_vad.window_size
        assert len(samples) == window, (
            f"VAD receives {len(samples)} samples instead of exactly window_size={window}"
        )
        self.fed += window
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


# --- Fake of the decoder ---------------------------------------------------

def decode(samples, sample_rate, *, dense=False):
    """Fake decoder: segments with times RELATIVE TO BLOCK START.

    Count and text depend deterministically on the CONTENT of the block,
    the times tile it. This makes any mix-up of blocks, any forgotten or
    doubled offset visible in values, not just in structure.
    ``dense`` forces at least one segment per block; then the global times
    tile the entire recording without gaps (examples).
    """
    block = np.ascontiguousarray(samples, dtype=np.float32)
    n = int(block.size)
    if n == 0:
        return []
    digest = hashlib.sha1(block.tobytes()).hexdigest()
    if dense:
        count = 1 + int(digest[:2], 16) % 3
    else:
        count = int(digest[:2], 16) % 4
    out = []
    for k in range(count):
        out.append(transcribe.TranscriptSegment(
            start=(k * n) / (count * sample_rate),
            end=((k + 1) * n) / (count * sample_rate),
            text=f"{digest[:8]}#{k}",
        ))
    return out


# --- Fake of the queue ------------------------------------------------------

class _FakeFuture:
    """Fake of the Future: the session may call EXACTLY cancel() and result().

    Any other point is an error (docs/architecture/chunking.md: if the list
    grows, the fake grows with it, and the test checks the fake eventually).
    """

    def __init__(self, queue, index):
        self._queue = queue
        self._index = index

    def cancel(self):
        return self._queue.on_cancel(self._index)

    def result(self):
        return self._queue.on_result(self._index)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise AssertionError(
            f"session uses future.{name}; only cancel() and result() are allowed"
        )


class FakeQueue:
    """Fake of the GPU queue: ``submit(samples) -> Future``.

    ``order`` is the order in which the queue completes the blocks (SS-1):
    ``result()`` on a block first executes all blocks that stand before it
    in this order -- so decoding really happens in the produced order, not
    just by name.
    ``started`` are the blocks the worker has already begun: for them
    ``cancel()`` returns False, exactly as measured on the real queue in
    sttich/server.py (docs/architecture/chunking.md).

    ``submitted``/``decoded``/``cancelled`` are test bookkeeping and not
    part of the seam.
    """

    def __init__(self, sample_rate, *, started=(), order=None, dense=False):
        self.sample_rate = sample_rate
        self.started = set(started)
        self.submitted = []     # samples per submission, in submission order
        self.decoded = []       # indices in DECODING order
        self.cancelled = []     # indices on which cancel() returned True
        self.results = {}       # index -> list from the decoder (times rel. to block start)
        self._order = None if order is None else list(order)
        self._dense = dense

    def submit(self, samples):
        assert isinstance(samples, np.ndarray), "submit() does not receive an np.ndarray"
        assert samples.dtype == np.float32, (
            f"submit() receives {samples.dtype} instead of float32"
        )
        index = len(self.submitted)
        self.submitted.append(np.array(samples, copy=True))
        return _FakeFuture(self, index)

    # --- Session view ---------------------------------------------------

    def on_cancel(self, index):
        if index in self.started or index in self.results:
            return False
        if index not in self.cancelled:
            self.cancelled.append(index)
        return True

    def on_result(self, index):
        if index in self.cancelled:
            raise CancelledError()
        for other in self._before(index):
            self._run(other)
        return self._run(index)

    # --- Internals ----------------------------------------------------------

    def _before(self, index):
        if self._order is None:
            return []
        order = [i for i in self._order if i < len(self.submitted)]
        if index not in order:
            return []
        return [i for i in order[:order.index(index)] if i not in self.cancelled]

    def _run(self, index):
        if index not in self.results:
            assert index not in self.cancelled, (
                f"cancelled block {index} is being decoded after all"
            )
            self.results[index] = decode(
                self.submitted[index], self.sample_rate, dense=self._dense,
            )
            self.decoded.append(index)
        return self.results[index]


# --- Reference and driver -----------------------------------------------------

def pcm_reference(data):
    """Reference for PCM s16le -> float32: explicit Little Endian, ``/32768.0``.

    Independent of numpy and of the machine (``struct`` with '<h'), measured
    against ffmpeg 9.0.1 (docs/architecture/chunking.md).
    """
    count = len(data) // 2
    values = struct.unpack("<%dh" % count, data[:2 * count])
    return np.array([v / 32768.0 for v in values], dtype=np.float32)


def reference(scenario, splits):
    """Reference: same block sequence directly from the chunker (proven).

    Fed in exactly the sample pieces that the byte pieces yield
    (a half sample waits for the next piece). ``per_feed`` is therefore
    the scale for SS-4: how many blocks are fixed after the i-th piece.
    """
    vad = FakeVad(
        scenario.recording, scenario.regions, scenario.delays,
        window_size=scenario.window_size,
    )
    chunker = stream.Chunker(
        vad, block_seconds=scenario.block_seconds, sample_rate=scenario.sample_rate,
    )
    blocks = []
    per_feed = []
    done_bytes = 0
    done_samples = 0
    for size in splits:
        done_bytes += size
        want = done_bytes // 2
        blocks.extend(chunker.feed(scenario.recording[done_samples:want]))
        done_samples = want
        per_feed.append(len(blocks))
    blocks.extend(chunker.finish())
    return blocks, per_feed


def expected_segments(scenario, blocks, *, dense=False):
    """Expectation for SS-1: block results in block order, each shifted by
    the offset of its block."""
    out = []
    for block in blocks:
        shift = block.offset / scenario.sample_rate
        for seg in decode(block.samples, scenario.sample_rate, dense=dense):
            out.append(transcribe.TranscriptSegment(
                start=seg.start + shift, end=seg.end + shift, text=seg.text,
            ))
    return out


def new_session(scenario, queue):
    vad = FakeVad(
        scenario.recording, scenario.regions, scenario.delays,
        window_size=scenario.window_size,
    )
    chunker = stream.Chunker(
        vad, block_seconds=scenario.block_seconds, sample_rate=scenario.sample_rate,
    )
    return stream.StreamSession(chunker, queue.submit, sample_rate=scenario.sample_rate)


Run = namedtuple("Run", "segments queue after_feed bytes_fed audio_seconds")


def drive(scenario, splits, *, order=None, dense=False):
    """Feeds the body in ``splits``-byte pieces through a fresh session.

    ``after_feed`` records after EVERY feed() how many blocks were already
    submitted at the return point -- the protocol for SS-4.
    """
    queue = FakeQueue(scenario.sample_rate, order=order, dense=dense)
    session = new_session(scenario, queue)
    after_feed = []
    pos = 0
    for size in splits:
        piece = scenario.body[pos:pos + size]
        pos += size
        assert session.feed(piece) is None, "feed() returns nothing"
        after_feed.append(len(queue.submitted))
    assert pos == len(scenario.body), "test error: pieces do not add up to the body"
    fed = session.bytes_fed
    seconds = session.audio_seconds
    segments = session.finish()
    return Run(segments, queue, after_feed, fed, seconds)


def assert_same(actual, expected, *, exact=False):
    """Segment for segment equal: text, start, end -- and the order."""
    assert isinstance(actual, list), "finish() does not return a list"
    assert [s.text for s in actual] == [s.text for s in expected], (
        "texts or their order differ"
    )
    for got, want in zip(actual, expected):
        assert isinstance(got, transcribe.TranscriptSegment)
        if exact:
            assert (got.start, got.end) == (want.start, want.end)
        else:
            assert got.start == pytest.approx(want.start, rel=1e-12, abs=1e-12)
            assert got.end == pytest.approx(want.end, rel=1e-12, abs=1e-12)


def assert_decoder_list_untouched(queue, *, dense=False):
    """The list from result() belongs to the decoder: its times stay block-local.

    If the session shifted in place instead of copying, a double shift
    would be invisible and a second reader would get wrong times.
    """
    for index, segments in queue.results.items():
        fresh = decode(queue.submitted[index], queue.sample_rate, dense=dense)
        read = [(s.start, s.end, s.text) for s in segments]
        expected = [(s.start, s.end, s.text) for s in fresh]
        assert read == expected, (
            "the session shifted the decoder's segments in place"
        )


# --- Generators -------------------------------------------------------------

_AMPS = (0, 1, 40, 900, 16384, 32767)


def build_pcm(amps, n, frame):
    """PCM s16le from 100-ms frames of varying loudness (alternating +a/-a).

    Each frame has exactly its amplitude as RMS, so the chunker's emergency
    cut has something to distinguish and the block positions differ.
    """
    if n == 0:
        return np.zeros(0, dtype=np.int16)
    idx = np.arange(n)
    amp = np.array(amps, dtype=np.int16)[(idx // frame) % len(amps)]
    sign = np.where(idx % 2 == 0, 1, -1).astype(np.int16)
    return (amp * sign).astype(np.int16)


@st.composite
def _region_plan(draw, n, span):
    """Speech regions (absolute samples) plus reporting delay per region.

    Crosses: no regions, adjacent regions, pauses, regions beyond the end
    (never reported: ongoing speech) and reporting delay -- so the block
    positions the session works against are truly different.
    """
    plan = draw(st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=max(1, span // 2)),
            st.one_of(st.integers(min_value=1, max_value=span),
                      st.integers(min_value=1, max_value=2 * span)),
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
def _splitting(draw, n):
    """Splitting of the body into byte pieces; the sum is always n."""
    mode = draw(st.integers(min_value=0, max_value=2))
    if mode == 0:
        lengths = [n]
    elif mode == 1:
        # Odd step sizes deliberately frequent: only then does a
        # piece boundary land MID-SAMPLE (SS-2), 1 byte hits every position.
        step = draw(st.one_of(
            st.just(1), st.just(3), st.just(7),
            st.integers(min_value=1, max_value=max(1, n)),
        ))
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
        lengths = [0] + lengths + [0]   # contract: feed() also accepts b""
    return lengths


class Scenario:
    """A recording as body (PCM s16le) plus everything around it."""

    def __init__(self, body, regions=(), delays=None, window_size=512,
                 block_seconds=stream.BLOCK_SECONDS, sample_rate=SR, splits=None,
                 other_splits=None, order_mode=0, order_seed=0, abort_after=0,
                 started_rule="keiner", amps=()):
        self.body = body
        self.recording = np.frombuffer(
            body[:2 * (len(body) // 2)], dtype="<i2",
        ).astype(np.float32) / 32768.0
        self.regions = list(regions)
        self.delays = None if delays is None else list(delays)
        self.window_size = window_size
        self.block_seconds = block_seconds
        self.sample_rate = sample_rate
        self.splits = [len(body)] if splits is None else list(splits)
        self.other_splits = (
            [len(body)] if other_splits is None else list(other_splits)
        )
        self.order_mode = order_mode
        self.order_seed = order_seed
        self.abort_after = abort_after
        self.started_rule = started_rule
        self.amps = tuple(amps)

    def __repr__(self):
        return (
            f"Scenario(bytes={len(self.body)}, sample_rate={self.sample_rate}, "
            f"block_seconds={self.block_seconds}, window_size={self.window_size}, "
            f"amps={self.amps}, regions={self.regions}, delays={self.delays}, "
            f"splits={self.splits}, other_splits={self.other_splits}, "
            f"order_mode={self.order_mode}, order_seed={self.order_seed}, "
            f"abort_after={self.abort_after}, started_rule={self.started_rule})"
        )


@st.composite
def _scenario(draw):
    sample_rate = draw(st.integers(min_value=10, max_value=40))
    block_seconds = float(draw(st.integers(min_value=1, max_value=5)))
    block_samples = int(block_seconds) * sample_rate
    window_size = draw(st.integers(min_value=1, max_value=12))
    n = draw(st.integers(min_value=0, max_value=3 * block_samples))
    amps = draw(st.lists(st.sampled_from(_AMPS), min_size=1, max_size=12))
    pcm = build_pcm(amps, n, max(1, sample_rate // 10))
    # A half sample at body end: the single byte is not a sample.
    tail = b"\x5a" if draw(st.booleans()) else b""
    body = pcm.astype("<i2").tobytes() + tail
    regions, delays = draw(_region_plan(n, block_samples))
    return Scenario(
        body, regions=regions, delays=delays, window_size=window_size,
        block_seconds=block_seconds, sample_rate=sample_rate,
        splits=draw(_splitting(len(body))),
        other_splits=draw(_splitting(len(body))),
        order_mode=draw(st.integers(min_value=0, max_value=3)),
        order_seed=draw(st.integers(min_value=0, max_value=2 ** 30)),
        abort_after=draw(st.integers(min_value=-1, max_value=30)),
        started_rule=draw(st.sampled_from(
            ("keiner", "der_erste", "jeder_zweite", "alle"),
        )),
        amps=amps,
    )


def completion_order(scenario, count):
    """Order in which the queue completes the blocks (SS-1)."""
    idx = list(range(count))
    if scenario.order_mode == 1:
        return idx[::-1]
    if scenario.order_mode == 2:
        return idx[1::2] + idx[0::2]
    if scenario.order_mode == 3:
        rnd = random.Random(scenario.order_seed)
        rnd.shuffle(idx)
        return idx
    return idx


def running_blocks(count, rule):
    """The blocks the worker has already begun (cancel() returns False)."""
    if rule == "keiner":
        return set()
    if rule == "alle":
        return set(range(count))
    if rule == "der_erste":
        return {0} & set(range(count))
    return {i for i in range(count) if i % 2 == 0}


# --- SS-1 --------------------------------------------------------------------

@given(_scenario())
def test_ss1_concatenation_in_block_order_with_offset(scenario):
    """SS-1: for every block sequence and EVERY completion order, the
    result is the concatenation of block results in block order, each
    time mark shifted by the offset of its block."""
    blocks, _ = reference(scenario, scenario.splits)
    order = completion_order(scenario, len(blocks))
    run = drive(scenario, scenario.splits, order=order)

    assert_same(run.segments, expected_segments(scenario, blocks))
    assert run.queue.decoded == order, (
        "test error or missing result: the queue did not process exactly "
        "the produced completion order"
    )
    assert len(set(run.queue.decoded)) == len(run.queue.decoded)
    assert_decoder_list_untouched(run.queue)


@given(_scenario())
def test_ss1_result_does_not_depend_on_completion_order(scenario):
    """SS-1, metamorphic: same recording, four completion orders
    (submission order, reversed, interleaved, mixed) -- one result."""
    blocks, _ = reference(scenario, scenario.splits)
    count = len(blocks)
    rnd = random.Random(scenario.order_seed)
    mixed = list(range(count))
    rnd.shuffle(mixed)
    orders = [
        list(range(count)),
        list(range(count))[::-1],
        list(range(count))[1::2] + list(range(count))[0::2],
        mixed,
    ]
    runs = [drive(scenario, scenario.splits, order=order) for order in orders]
    for run in runs[1:]:
        assert_same(run.segments, runs[0].segments, exact=True)
    starts = [s.start for s in runs[0].segments]
    assert starts == sorted(starts), "time marks never rise in completion order"


# --- SS-2 --------------------------------------------------------------------

@given(_scenario())
def test_ss2_splitting_is_transport_not_content(scenario):
    """SS-2: for every body and EVERY splitting into byte pieces, also mid-
    sample, the session delivers the same as for the body in one piece."""
    whole = drive(scenario, [len(scenario.body)])
    for splits in (scenario.splits, scenario.other_splits):
        run = drive(scenario, splits)
        assert_same(run.segments, whole.segments, exact=True)
        assert run.bytes_fed == len(scenario.body) == whole.bytes_fed
        assert run.audio_seconds == whole.audio_seconds
        assert len(run.queue.submitted) == len(whole.queue.submitted), (
            "different splitting, different block sequence"
        )
        for got, want in zip(run.queue.submitted, whole.queue.submitted):
            assert np.array_equal(got, want), (
                "block samples depend on the splitting "
                "(half sample lost?)"
            )


# --- SS-3 --------------------------------------------------------------------

@given(_scenario())
def test_ss3_abort_clears_the_queue_and_delivers_nothing(scenario):
    """SS-3: after the abort, none of the not-yet-started blocks
    remain in the queue, and the result is never delivered."""
    queue = FakeQueue(scenario.sample_rate)
    session = new_session(scenario, queue)
    pos = 0
    for size in scenario.splits[:max(0, scenario.abort_after)]:
        session.feed(scenario.body[pos:pos + size])
        pos += size

    submitted_count = len(queue.submitted)
    running = running_blocks(submitted_count, scenario.started_rule)
    queue.started.update(running)        # the worker has begun these blocks
    waiting = [i for i in range(submitted_count) if i not in running]

    session.abort()
    assert sorted(queue.cancelled) == waiting, (
        "abort() must cancel every not-yet-started block and no other"
    )
    session.abort()                      # idempotent, also before the first feed()

    with pytest.raises(stream.SessionAborted):
        session.feed(b"\x00\x00")
    with pytest.raises(stream.SessionAborted):
        session.finish()

    assert len(queue.submitted) == submitted_count, (
        "after the abort nothing may be submitted anymore"
    )
    assert set(queue.decoded).isdisjoint(waiting), (
        "a cancelled block was decoded after all"
    )


# --- SS-4 --------------------------------------------------------------------

@given(_scenario())
def test_ss4_each_block_exactly_once_and_still_in_this_call(scenario):
    """SS-4: each block is submitted exactly once, and still in the
    feed call that receives it from the chunker -- never only at the end."""
    for splits in (scenario.splits, scenario.other_splits):
        blocks, per_feed = reference(scenario, splits)
        run = drive(scenario, splits)
        assert run.after_feed == per_feed, (
            "at the return from feed() exactly the blocks must have been "
            "submitted that the chunker yielded through this call "
            f"(expected {per_feed}, recorded {run.after_feed})"
        )
        assert len(run.queue.submitted) == len(blocks), (
            "each block exactly once in the queue"
        )
        for got, block in zip(run.queue.submitted, blocks):
            assert got.dtype == np.float32
            assert np.array_equal(got, block.samples), (
                "what was submitted is not the chunker's block"
            )


# --- Contract (public interface) -----------------------------------------------

def test_contract_module_surface():
    assert stream.BYTES_PER_SAMPLE == 2
    assert stream.PCM_FULL_SCALE == 32768.0
    assert issubclass(stream.SessionAborted, RuntimeError)

    sig = inspect.signature(stream.StreamSession.__init__)
    assert list(sig.parameters) == ["self", "chunker", "submit", "sample_rate"]
    assert sig.parameters["sample_rate"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["sample_rate"].default == audio.TARGET_SAMPLE_RATE
    for name in ("feed", "finish", "abort"):
        assert callable(getattr(stream.StreamSession, name))
    for name in ("bytes_fed", "audio_seconds"):
        assert isinstance(getattr(stream.StreamSession, name), property)


_EVEN_BYTES = st.one_of(
    st.binary(min_size=0, max_size=64).map(lambda b: b[:2 * (len(b) // 2)]),
    st.lists(st.integers(min_value=-32768, max_value=32767), max_size=40).map(
        lambda vs: struct.pack("<%dh" % len(vs), *vs),
    ),
)


@given(_EVEN_BYTES)
def test_contract_pcm_s16le_to_float32(data):
    """Contract: exactly len//2 samples, float32, value = int16 (LE) / 32768.0."""
    got = stream.pcm_s16le_to_float32(data)
    assert isinstance(got, np.ndarray)
    assert got.dtype == np.float32
    assert len(got) == len(data) // 2
    assert np.array_equal(got, pcm_reference(data)), (
        "value is int16 Little Endian divided by 32768.0 (measured against ffmpeg)"
    )


@given(_scenario())
def test_contract_bytes_fed_audio_seconds_and_second_finish(scenario):
    """Contract: bytes_fed counts every byte, audio_seconds only complete
    samples; a second finish() raises RuntimeError."""
    queue = FakeQueue(scenario.sample_rate)
    session = new_session(scenario, queue)
    assert session.bytes_fed == 0
    assert session.audio_seconds == 0.0
    pos = 0
    for size in scenario.splits:
        session.feed(scenario.body[pos:pos + size])
        pos += size
        assert session.bytes_fed == pos
        assert session.audio_seconds == (pos // 2) / scenario.sample_rate
    assert isinstance(session.finish(), list)
    with pytest.raises(RuntimeError):
        session.finish()


# --- Examples (requester's examples) -----------------------------------------------

def example_scenario(seconds, **kwargs):
    """Recording at 16 kHz with speech pauses every 10 s, as body in PCM s16le."""
    n = int(seconds * SR)
    pcm = build_pcm(_AMPS, n, SR // 10)
    regions = []
    pos = 0
    while pos + 9 * SR <= n:
        regions.append((pos, pos + 9 * SR))
        pos += 10 * SR
    return Scenario(
        pcm.astype("<i2").tobytes(), regions=regions, amps=_AMPS, **kwargs,
    )


@pytest.fixture(scope="module")
def recording_70s():
    return example_scenario(70.0)


def test_example_70s_in_100ms_pieces(recording_70s):
    """70 s in 3200-byte pieces: every block is submitted before exactly
    this feed() call returns -- not only at finish(); finish() gives
    ONE result whose time marks run continuously over the 70 s."""
    scenario = recording_70s
    splits = [3200] * (len(scenario.body) // 3200)
    blocks, per_feed = reference(scenario, splits)
    run = drive(scenario, splits, dense=True)

    assert run.after_feed == per_feed
    assert max(run.after_feed) >= 1, "no single block during the recording"
    assert len(blocks) >= 2, "test error: this example needs several blocks"
    assert_same(run.segments, expected_segments(scenario, blocks, dense=True))

    segs = run.segments
    assert segs, "empty result"
    assert segs[0].start == pytest.approx(0.0, abs=1e-9)
    assert segs[-1].end == pytest.approx(70.0, abs=1e-9)
    for prev, nxt in zip(segs, segs[1:]):
        assert nxt.start == pytest.approx(prev.end, abs=1e-9), (
            "gap or jump in the time axis (offset forgotten or doubled)"
        )


def test_example_same_body_three_times(recording_70s):
    """In one piece, in 3200-byte pieces, and in pieces of varying size
    that land mid-sample (1, 7, 4095 bytes): same result, character
    for character and time mark for time mark."""
    scenario = recording_70s
    n = len(scenario.body)
    varying = []
    rest = n
    while rest:
        for size in (1, 7, 4095):
            take = min(size, rest)
            if take:
                varying.append(take)
                rest -= take
    runs = [
        drive(scenario, [n], dense=True),
        drive(scenario, [3200] * (n // 3200), dense=True),
        drive(scenario, varying, dense=True),
    ]
    for run in runs[1:]:
        assert_same(run.segments, runs[0].segments, exact=True)
        assert run.bytes_fed == n
        for got, want in zip(run.queue.submitted, runs[0].queue.submitted):
            assert np.array_equal(got, want)


def test_example_reversed_completion(recording_70s):
    """A queue that completes the blocks in reverse (last block first):
    the result is still the concatenation in block order, time marks
    rise, never in completion order."""
    scenario = recording_70s
    splits = [3200] * (len(scenario.body) // 3200)
    blocks, _ = reference(scenario, splits)
    reversed_order = list(range(len(blocks)))[::-1]
    run = drive(scenario, splits, order=reversed_order, dense=True)

    assert run.queue.decoded == reversed_order, (
        "test error: the fake did not complete in reverse"
    )
    assert_same(run.segments, expected_segments(scenario, blocks, dense=True))
    starts = [s.start for s in run.segments]
    assert starts == sorted(starts)
    assert run.segments[-1].end == pytest.approx(70.0, abs=1e-9)


def test_example_bytes_to_samples():
    """Bytes -> samples, measured against ffmpeg."""
    got = stream.pcm_s16le_to_float32(b"\x00\x80\x00\x40\xff\x7f\x00\x00")
    assert got.dtype == np.float32
    assert len(got) == 4
    assert got[0] == -1.0
    assert got[1] == 0.5
    assert got[2] == pytest.approx(0.999969482, abs=1e-9)
    assert got[3] == 0.0


def test_example_abort_with_one_running_block(recording_70s):
    """Three blocks are submitted, one has begun: abort() removes the two
    not-yet-started from the queue (they are never decoded), and a
    finish() afterwards delivers no result."""
    scenario = recording_70s
    queue = FakeQueue(SR)
    session = new_session(scenario, queue)
    pos = 0
    while pos < len(scenario.body) and len(queue.submitted) < 3:
        session.feed(scenario.body[pos:pos + 3200])
        pos += 3200
    assert len(queue.submitted) == 3, (
        "three blocks must already be submitted during the recording"
    )

    queue.started.add(0)                 # the first block is already running
    session.abort()

    assert sorted(queue.cancelled) == [1, 2]
    with pytest.raises(stream.SessionAborted):
        session.finish()
    assert queue.decoded == [], "no block of the aborted session is decoded"


def test_example_empty_body():
    """Empty body (feed() never called or only with b''): finish() gives an
    empty list, and no block was ever submitted."""
    scenario = Scenario(b"")
    for splits in ([], [0], [0, 0]):
        run = drive(scenario, splits)
        assert run.segments == []
        assert run.queue.submitted == []
        assert run.bytes_fed == 0
        assert run.audio_seconds == 0.0


def test_example_odd_byte_count():
    """Body with 3201 bytes: the single byte waits, audio_seconds computes
    with 1600 samples, bytes_fed is 3201."""
    scenario = Scenario(build_pcm(_AMPS, 1600, SR // 10).astype("<i2").tobytes()
                        + b"\x5a")
    assert len(scenario.body) == 3201
    blocks, _ = reference(scenario, [3201])
    assert [len(b.samples) for b in blocks] == [1600], (
        "the half sample must not become a sample"
    )
    queue = FakeQueue(SR)
    session = new_session(scenario, queue)
    session.feed(scenario.body)
    assert session.bytes_fed == 3201
    assert session.audio_seconds == 1600 / SR
    assert_same(session.finish(), expected_segments(scenario, blocks))
