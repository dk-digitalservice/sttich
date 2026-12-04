"""Block formation during recording (docs/architecture/chunking.md).

The chunker tiles the live recording into blocks of at most
``BLOCK_SECONDS``, cut at speech pauses. WHY (measurement series 2026-09-21):
cuts in the middle of speech cost words (60-s window 21.7% vs
19.9% WER); cuts at pauses cost nothing. And a block is emitted as soon
as the input extends ``BLOCK_SECONDS`` past its start, not only at the
end: only then does the GPU compute during recording, and the wait after
stop is at most the compute time of one block.

The VAD is a parameter (interface like sherpa's ``VoiceActivityDetector``)
so that tests can use a stub and never load a model. It only decides
WHERE to cut; each block then passes unchanged through faster-whisper.

The ``StreamSession`` builds on that: it takes the recording as a byte
stream (PCM s16le) in arbitrary chunk sizes, submits each completed block
immediately to the GPU queue, and assembles the results at the end in
block order on a global time axis.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace

import numpy as np

from . import audio, transcribe

# Whisper sees 30 s at a time; 28 s leave buffer (like WHISPER_BLOCK_SECONDS).
BLOCK_SECONDS = 28.0
# Search range of the emergency cut — same calculation as transcribe._fw_windows.
CUT_SEARCH_SECONDS = transcribe.FW_CUT_SEARCH_SECONDS

# PCM s16le: two bytes per sample, and the value is int16 / 32768.0. MEASURED
# against ffmpeg 9.0.1 (-f s16le after -f f32le is bit-identical; /32767.0
# is NOT). WHY: this exact ffmpeg is what audio.decode uses for the file
# path, so the stream is only numerically the same audio as the file with
# this factor — a prerequisite for the stream measurement run to compare
# its WER against the reference values (chunking.md).
BYTES_PER_SAMPLE: int = 2
PCM_FULL_SCALE: float = 32768.0

_EMPTY = np.zeros(0, dtype=np.float32)


@dataclass(frozen=True)
class Block:
    """A block of the recording: ``offset`` is the index of its first sample."""

    offset: int
    samples: np.ndarray


def build_vad(vad_model: str, num_threads: int = 1):
    """Production sherpa Silero VAD, configured like the existing path."""
    return transcribe._build_vad(vad_model, num_threads)


class Chunker:
    """Takes the recording in pieces of arbitrary size and emits blocks."""

    def __init__(
        self,
        vad,
        *,
        block_seconds: float = BLOCK_SECONDS,
        sample_rate: int = audio.TARGET_SAMPLE_RATE,
    ) -> None:
        self._vad = vad
        self._window = int(vad.config.silero_vad.window_size)
        # max(1, ...): a stub with tiny values must not yield a block of
        # length 0 (infinite loop) nor a frame of length 0.
        self._block_samples = max(1, int(block_seconds * sample_rate))
        self._frame = max(1, int(sample_rate) // 10)                  # 100 ms
        self._search = max(1, int(CUT_SEARCH_SECONDS * sample_rate))
        self._chunks: list[np.ndarray] = []   # buffer, merged on demand
        self._buffer_start = 0                # absolute index of _chunks[0][0]
        self._total = 0                       # total samples fed
        self._vad_pos = 0                     # fed to the VAD (n * window)
        self._regions: list[tuple[int, int]] = []   # confirmed speech regions
        self._block_start = 0
        self._done = False

    # --- Interface ----------------------------------------------------------

    def feed(self, samples: np.ndarray) -> list[Block]:
        """Appends samples and returns the blocks that are now determined."""
        chunk = np.asarray(samples, dtype=np.float32)
        if chunk.size:
            self._chunks.append(chunk)
            self._total += int(chunk.size)
        blocks = []
        while self._total >= self._block_start + self._block_samples:
            mark = self._block_start + self._block_samples
            self._advance_vad(mark)
            blocks.append(self._emit(self._cut(mark)))
        self._advance_vad(self._total)
        self._trim()
        return blocks

    def finish(self) -> list[Block]:
        """The remainder as exactly one block; a second call returns []."""
        if self._done:
            return []
        self._done = True
        if self._total <= self._block_start:
            return []
        block = self._emit(self._total)
        self._chunks = []
        self._buffer_start = self._total
        return [block]

    # --- VAD ----------------------------------------------------------------

    def _advance_vad(self, limit: int) -> None:
        """Advances the VAD up to the last full window BEFORE ``limit``.

        This is exactly where BS-1 hangs: if fed as far as possible before
        a decision, it would see speech regions beyond its mark, and the
        block sequence would depend on chunking instead of the recording.
        Only full windows go in; otherwise chunking would shift the VAD's
        windowing in production (chunking.md).
        """
        window = self._window
        limit -= limit % window
        if self._vad_pos + window > limit:
            return
        data = self._flat()
        while self._vad_pos + window <= limit:
            lo = self._vad_pos - self._buffer_start
            self._vad.accept_waveform(data[lo:lo + window])
            self._vad_pos += window
            while not self._vad.empty():
                speech = self._vad.front
                start = int(speech.start)
                self._regions.append((start, start + len(speech.samples)))
                self._vad.pop()

    # --- Cut ----------------------------------------------------------------

    def _pauses(self):
        """Pauses confirmed by the VAD: before the first and between two
        reported speech regions.

        NO cutting after the last reported region: ongoing, not-yet-reported
        speech may be there (BS-4).
        """
        regions = self._regions
        if not regions:
            return
        if regions[0][0] > 0:
            yield 0, regions[0][0]
        for (_, end), (start, _) in zip(regions, regions[1:]):
            if end < start:
                yield end, start

    def _cut(self, mark: int) -> int:
        """Where the block that is due at ``mark`` ends.

        The LAST confirmed pause wins; the cut is at its midpoint
        (chunking.md). Exception: the pause in which the block already
        STARTS — there, the midpoint of its remainder would be another cut
        in the same pause, and the next block would halve the remainder
        again, down to one sample, while 25 s of audio remain uncut.
        In it, the cut is at its END (start of the next speech), so each
        pause yields at most one cut.
        """
        start = self._block_start
        cut = None
        for lo, hi in self._pauses():
            hi = min(hi, mark)
            if lo > start:
                if lo <= hi:
                    cut = (lo + hi) // 2
            elif start < hi:
                cut = hi
        if cut is None:
            cut = self._quietest(start, mark)
        # Clamped so that gapless tiling (BS-2) and block length (BS-3) do
        # not depend on the cut rule.
        return min(max(cut, start + 1), mark)

    def _quietest(self, start: int, mark: int) -> int:
        """Emergency cut during continuous speech: midpoint of the quietest
        100 ms frame in the last ``CUT_SEARCH_SECONDS`` before the mark
        (RMS, like _fw_windows)."""
        frame = self._frame
        lo = max(start, mark - self._search)
        seg = self._flat()[lo - self._buffer_start:mark - self._buffer_start]
        usable = len(seg) // frame * frame
        if not usable:
            return mark
        frames = seg[:usable].reshape(-1, frame)
        quietest = int(np.argmin(np.sqrt(np.mean(frames * frames, axis=1))))
        return lo + quietest * frame + frame // 2

    # --- Buffer -------------------------------------------------------------

    def _flat(self) -> np.ndarray:
        """The buffer as a single piece; concatenates only when needed."""
        if len(self._chunks) != 1:
            self._chunks = [np.concatenate(self._chunks) if self._chunks else _EMPTY]
        return self._chunks[0]

    def _emit(self, cut: int) -> Block:
        data = self._flat()
        block = Block(
            offset=self._block_start,
            samples=data[self._block_start - self._buffer_start:cut - self._buffer_start].copy(),
        )
        self._block_start = cut
        return block

    def _trim(self) -> None:
        """Frees the beginning that neither blocks nor VAD still need.

        Without this, a 1:52 h recording would hold 6.7 GB of float32 in
        memory.
        """
        keep = min(self._block_start, self._vad_pos) - self._buffer_start
        if keep > 0:
            self._chunks = [self._flat()[keep:]]
            self._buffer_start += keep


def pcm_s16le_to_float32(data: bytes) -> np.ndarray:
    """PCM s16le to float32, little-endian independent of the machine.

    Exactly ``len(data) // 2`` samples. A half sample does not belong here:
    the single byte waits in the session for the next piece (SS-2);
    ``len(data)`` is always even here.
    """
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / PCM_FULL_SCALE


class SessionAborted(RuntimeError):
    """After ``abort()``: the result is never delivered (SS-3)."""


class StreamSession:
    """A recording as a byte stream: compute blocks immediately, text at end.

    A single consumer, no lock: ``feed()``, ``finish()``, and ``abort()``
    come from the same request handler and are never concurrent — the abort
    comes from its error path. Whoever changes that needs more than a state
    word: a ``feed()`` that enqueues during an ``abort()`` survives the
    abort.

    The chunker is passed in because the sherpa VAD is stateful and each
    session needs its own; the queue is passed in as a function so tests can
    replace it. From its ``Future`` the session uses exactly ``cancel()``
    and ``result()``, nothing more (chunking.md).
    """

    def __init__(
        self,
        chunker: Chunker,
        submit: Callable[[np.ndarray], Future],
        *,
        sample_rate: int = audio.TARGET_SAMPLE_RATE,
    ) -> None:
        self._chunker = chunker
        self._submit = submit
        self._sample_rate = sample_rate
        self._rest = b""            # half sample, waits for the next piece
        self._bytes_fed = 0
        self._blocks: list[tuple[int, Future]] = []   # in BLOCK ORDER
        self._state = "offen"       # "offen" | "beendet" | "abgebrochen"

    # --- Interface ----------------------------------------------------------

    def feed(self, data: bytes) -> None:
        """Appends bytes; every block from them is enqueued by the time
        this returns.

        Any length, including 0 and odd numbers. The half sample waits for
        the next piece: truncated, each piece would lose a sample, and the
        entire time axis would drift (SS-2).
        """
        self._require_open()
        self._bytes_fed += len(data)
        data = self._rest + data
        whole = len(data) - len(data) % BYTES_PER_SAMPLE
        self._rest = data[whole:]
        self._enqueue(self._chunker.feed(pcm_s16le_to_float32(data[:whole])))

    def finish(self) -> list[transcribe.TranscriptSegment]:
        """Enqueue the remainder block, then collect everything in BLOCK
        ORDER.

        The order costs nothing: ``_blocks`` is in block order, regardless
        of when each future finishes (SS-1). Shifting uses ``replace``,
        never in place — the segment list belongs to the decoder, and in
        place a double shift would be invisible. A waiting half sample
        expires silently here; what makes it a 400 is up to the caller via
        ``bytes_fed``.
        """
        self._require_open()
        self._state = "beendet"
        self._enqueue(self._chunker.finish())
        blocks, self._blocks = self._blocks, []
        segments: list[transcribe.TranscriptSegment] = []
        for offset, future in blocks:
            shift = offset / self._sample_rate
            segments.extend(
                replace(seg, start=seg.start + shift, end=seg.end + shift)
                for seg in future.result()
            )
        return segments

    def abort(self) -> None:
        """Discards the session and cancels all not-yet-started blocks.

        Idempotent, also before the first ``feed()``. ``cancel()`` only
        takes what has not started (measured: on a running block it returns
        False) — its GPU time is gone and its result is discarded.
        ``abort()`` does not stop the GPU; SS-3 does not require it either.
        """
        self._state = "abgebrochen"
        for _, future in self._blocks:
            future.cancel()
        self._blocks = []
        self._rest = b""

    @property
    def bytes_fed(self) -> int:
        """Bytes that ``feed()`` has received in total, including a waiting
        half sample."""
        return self._bytes_fed

    @property
    def audio_seconds(self) -> float:
        """Complete samples / ``sample_rate``; the half sample does not count."""
        return (self._bytes_fed // BYTES_PER_SAMPLE) / self._sample_rate

    # --- Internals ------------------------------------------------------------

    def _enqueue(self, blocks: list[Block]) -> None:
        """Enqueue every block IMMEDIATELY, still in this call (SS-4).

        Collecting and only enqueuing at ``finish()`` would pass SS-1, SS-2,
        and SS-3 cleanly and yet rob the stream of its purpose: the GPU
        should compute during recording, not only after stop.
        """
        for block in blocks:
            self._blocks.append((block.offset, self._submit(block.samples)))

    def _require_open(self) -> None:
        if self._state == "abgebrochen":
            raise SessionAborted("the session was aborted")
        if self._state == "beendet":
            raise RuntimeError("the session is finished")
