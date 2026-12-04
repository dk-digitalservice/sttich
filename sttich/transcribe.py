"""Transcription via sherpa-onnx (Parakeet TDT v3 ONNX INT8).

The model delivers the best quality when it sees as much audio in one
piece as possible: speech recognition and the rendering of numbers and
proper names need context. Short recordings are therefore decoded in ONE
pass; long ones are only split at silence phases into large blocks
(<= ``BLOCK_MAX_SECONDS``), because the ONNX export aborts beyond ~5 min
with a self_attn broadcast error. For speaker assignment, each block's
result is split back into fine segments based on the token pauses (pure
post-processing, no effect on the text).

Earlier, each VAD micro-segment (~20s) was instead decoded individually —
that cost context, led to wrong language detection (English intrusions)
and mangled numbers, and was abandoned.

Decoding is fixed to ``greedy_search`` — ``modified_beam_search`` has a
known hallucination bug with Parakeet TDT.

sherpa-onnx is deliberately imported at runtime so that the pure
Python parts (CLI, merge, output) stay testable without the heavy
dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from . import audio
from .models import ModelPaths, models_dir

ProgressFn = Callable[[str], None]


@dataclass
class TranscriptSegment:
    """A transcribed speech segment with global timestamps (seconds)."""

    start: float
    end: float
    text: str


# Maximum block length for a single decode pass. Parakeet TDT v3
# (ONNX) crashes beyond ~5 min with a self_attn broadcast error
# (empirical: 4.7 min ok, 9.5 min crash). 180s leaves a comfortable
# buffer and retains full sentence/paragraph context (in contrast to the
# old 20s fragmentation).
BLOCK_MAX_SECONDS = 180.0

# Token pause from which re-segmenting starts a new segment. Pure
# post-processing for speaker assignment — does not affect the text.
GAP_THRESHOLD_SECONDS = 0.7

# Whisper processes a hard 30s window. We pack speech regions at
# silence into blocks of <= 28s (buffer) and decode each block
# individually.
WHISPER_BLOCK_SECONDS = 28.0


def _segments_from_tokens(
    tokens: list[str],
    timestamps: list[float],
    durations: list[float],
    offset: float = 0.0,
    gap_threshold: float = GAP_THRESHOLD_SECONDS,
) -> list[TranscriptSegment]:
    """Splits a decode result into segments based on the token pauses.

    `tokens` are subword units (with a leading space as word boundary),
    `timestamps`/`durations` are chunk-local in seconds. `offset` is added
    to all times (global block start). A new segment starts as soon as the
    gap between two tokens exceeds `gap_threshold`.
    """
    if not tokens:
        return []

    def _make(start_idx: int, end_idx: int) -> TranscriptSegment:
        text = "".join(tokens[start_idx : end_idx + 1]).strip()
        end_dur = durations[end_idx] if end_idx < len(durations) else 0.0
        return TranscriptSegment(
            start=offset + timestamps[start_idx],
            end=offset + timestamps[end_idx] + end_dur,
            text=text,
        )

    segments: list[TranscriptSegment] = []
    start_idx = 0
    for i in range(1, len(tokens)):
        if timestamps[i] - timestamps[i - 1] > gap_threshold:
            segments.append(_make(start_idx, i - 1))
            start_idx = i
    segments.append(_make(start_idx, len(tokens) - 1))
    return segments


def _pack_blocks(
    regions: list[tuple[float, float]],
    max_seconds: float = BLOCK_MAX_SECONDS,
) -> list[tuple[float, float]]:
    """Packs consecutive speech regions into the largest possible blocks.

    A block grows as long as its total span does not exceed
    `max_seconds`; otherwise a new block starts. The cut therefore lies in
    the silence between two regions.
    """
    if not regions:
        return []

    blocks: list[tuple[float, float]] = []
    start, end = regions[0]
    for region_start, region_end in regions[1:]:
        if region_end - start <= max_seconds:
            end = region_end
        else:
            blocks.append((start, end))
            start, end = region_start, region_end
    blocks.append((start, end))
    return blocks


def _build_recognizer(models: ModelPaths, num_threads: int):
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=models.encoder,
        decoder=models.decoder,
        joiner=models.joiner,
        tokens=models.tokens,
        num_threads=num_threads,
        sample_rate=audio.TARGET_SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",   # required for Parakeet TDT
        model_type="nemo_transducer",
    )


def _build_vad(vad_model: str, num_threads: int,
               max_speech_seconds: float = BLOCK_MAX_SECONDS):
    import sherpa_onnx

    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = vad_model
    config.silero_vad.threshold = 0.5
    config.silero_vad.min_silence_duration = 0.5
    config.silero_vad.min_speech_duration = 0.25
    # Cap a single speech region at the block boundary so that even
    # pauseless continuous speech never produces a decode block that is
    # too long.
    config.silero_vad.max_speech_duration = max_speech_seconds
    config.sample_rate = audio.TARGET_SAMPLE_RATE
    config.num_threads = num_threads

    return sherpa_onnx.VoiceActivityDetector(
        config, buffer_size_in_seconds=BLOCK_MAX_SECONDS + 30
    )


def _speech_regions(
    samples: np.ndarray, vad_model: str, num_threads: int,
    max_speech_seconds: float = BLOCK_MAX_SECONDS,
) -> list[tuple[float, float]]:
    """Finds the speech regions (start/end in seconds) via Silero-VAD."""
    sample_rate = audio.TARGET_SAMPLE_RATE
    vad = _build_vad(vad_model, num_threads, max_speech_seconds)
    window_size = vad.config.silero_vad.window_size

    regions: list[tuple[float, float]] = []

    def _drain(flush: bool = False) -> None:
        if flush:
            vad.flush()
        while not vad.empty():
            speech = vad.front
            start = speech.start / sample_rate
            end = (speech.start + len(speech.samples)) / sample_rate
            regions.append((start, end))
            vad.pop()

    i = 0
    n = len(samples)
    while i + window_size <= n:
        vad.accept_waveform(samples[i : i + window_size])
        i += window_size
        if not vad.empty():
            _drain()
    if i < n:
        vad.accept_waveform(samples[i:n])
    _drain(flush=True)

    regions.sort()
    return regions


def _decode_block(recognizer, samples: np.ndarray, offset: float) -> list[TranscriptSegment]:
    """Decodes ONE block in a single pass and re-segments by token pauses."""
    sample_rate = audio.TARGET_SAMPLE_RATE
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, samples)
    recognizer.decode_stream(stream)
    result = stream.result

    tokens = list(result.tokens)
    timestamps = [float(t) for t in (result.timestamps or [])]
    durations = [float(d) for d in (getattr(result, "durations", None) or [])]
    if not tokens or len(timestamps) != len(tokens):
        # No timestamp detail -> the whole block as a single segment.
        text = result.text.strip()
        if not text:
            return []
        return [TranscriptSegment(start=offset, end=offset + len(samples) / sample_rate, text=text)]

    segs = _segments_from_tokens(tokens, timestamps, durations, offset=offset)
    return [s for s in segs if s.text]


def transcribe(
    samples: np.ndarray,
    models: ModelPaths,
    num_threads: int = 4,
    progress: Optional[ProgressFn] = None,
    on_block: Optional[Callable[[int, int], None]] = None,
) -> list[TranscriptSegment]:
    """Transcribes a 16 kHz mono float32 array.

    Decodes the largest possible contiguous blocks (full context) instead
    of VAD micro-fragments — the latter massively degraded quality and
    language detection. Short recordings run in ONE pass; long ones are
    only split at silence phases into blocks of <= ``BLOCK_MAX_SECONDS``
    (the ONNX model crashes beyond ~5 min). The result of each block is
    split back into fine segments based on the token pauses for speaker
    assignment.

    Returns a list of `TranscriptSegment` sorted by start time, with
    global timestamps.
    """
    sample_rate = audio.TARGET_SAMPLE_RATE
    recognizer = _build_recognizer(models, num_threads)
    total_dur = len(samples) / sample_rate

    if total_dur <= BLOCK_MAX_SECONDS:
        blocks: list[tuple[float, float]] = [(0.0, total_dur)]
    else:
        regions = _speech_regions(samples, models.vad, num_threads)
        blocks = _pack_blocks(regions, BLOCK_MAX_SECONDS)

    total_blocks = len(blocks)
    if on_block:
        on_block(0, total_blocks)

    segments: list[TranscriptSegment] = []
    for done, (block_start, block_end) in enumerate(blocks, start=1):
        i0 = int(block_start * sample_rate)
        i1 = int(block_end * sample_rate)
        chunk = samples[i0:i1]
        if chunk.size == 0:
            if on_block:
                on_block(done, total_blocks)
            continue
        segments.extend(_decode_block(recognizer, chunk, offset=block_start))
        if on_block:
            on_block(done, total_blocks)

    segments.sort(key=lambda s: s.start)
    if progress:
        progress(f"{len(segments)} speech segment(s) transcribed ({len(blocks)} block(s))")
    return segments


# --- Whisper path ------------------------------------------------------------

def _split_long_regions(
    regions: list[tuple[float, float]], max_seconds: float
) -> list[tuple[float, float]]:
    """Hard-splits individual speech regions that exceed ``max_seconds``.

    Needed for Whisper (30s window): continuous speech must be broken into
    pieces of <= ``max_seconds`` before it is packed.
    """
    out: list[tuple[float, float]] = []
    for r0, r1 in regions:
        t = r0
        while r1 - t > max_seconds:
            out.append((t, t + max_seconds))
            t += max_seconds
        out.append((t, r1))
    return out


def _build_whisper(models: ModelPaths, language: str, num_threads: int):
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=models.whisper_encoder,
        decoder=models.whisper_decoder,
        tokens=models.whisper_tokens,
        language=language,
        task="transcribe",
        num_threads=num_threads,
        decoding_method="greedy_search",
        enable_segment_timestamps=True,
    )


def _whisper_segments(result, offset: float) -> list[TranscriptSegment]:
    """Builds TranscriptSegments from Whisper's segment timestamps (chunk-local)."""
    texts = list(getattr(result, "segment_texts", None) or [])
    starts = [float(t) for t in (getattr(result, "segment_timestamps", None) or [])]
    durs = [float(d) for d in (getattr(result, "segment_durations", None) or [])]

    if texts and len(starts) == len(texts):
        segs: list[TranscriptSegment] = []
        for txt, st, du in zip(texts, starts, durs or [0.0] * len(texts)):
            t = txt.strip()
            if t:
                segs.append(TranscriptSegment(start=offset + st, end=offset + st + du, text=t))
        return segs

    # No segment detail -> the whole block as a single segment.
    text = result.text.strip()
    return [TranscriptSegment(start=offset, end=offset, text=text)] if text else []


def transcribe_whisper(
    samples: np.ndarray,
    models: ModelPaths,
    language: str = "de",
    num_threads: int = 4,
    progress: Optional[ProgressFn] = None,
    on_block: Optional[Callable[[int, int], None]] = None,
) -> list[TranscriptSegment]:
    """Transcribes via Whisper (sherpa-onnx) with forced language.

    Since Whisper only sees a 30s window, the speech regions are packed at
    silence into blocks of <= ``WHISPER_BLOCK_SECONDS`` (long regions are
    hard-split) and decoded individually. Whisper's segment timestamps
    yield fine sub-block segments for the later speaker assignment.
    """
    sample_rate = audio.TARGET_SAMPLE_RATE
    recognizer = _build_whisper(models, language, num_threads)
    total_dur = len(samples) / sample_rate

    regions = _speech_regions(samples, models.vad, num_threads)
    if regions:
        blocks = _pack_blocks(_split_long_regions(regions, WHISPER_BLOCK_SECONDS), WHISPER_BLOCK_SECONDS)
    else:
        blocks = [(0.0, total_dur)]

    total_blocks = len(blocks)
    if on_block:
        on_block(0, total_blocks)

    segments: list[TranscriptSegment] = []
    for done, (block_start, block_end) in enumerate(blocks, start=1):
        chunk = samples[int(block_start * sample_rate) : int(block_end * sample_rate)]
        if chunk.size:
            stream = recognizer.create_stream()
            stream.accept_waveform(sample_rate, chunk)
            recognizer.decode_stream(stream)
            segments.extend(_whisper_segments(stream.result, offset=block_start))
        if on_block:
            on_block(done, total_blocks)

    segments.sort(key=lambda s: s.start)
    if progress:
        progress(f"{len(segments)} speech segment(s) transcribed ({len(blocks)} block(s), Whisper)")
    return segments


# --- faster-whisper path (CTranslate2) ---------------------------------------

# large-v3-turbo with beam 5, batched. On the GTX 1080 (int8) for the
# 5-min asset: 7.6 s at 19.9 % WER, sherpas greedy Whisper (CPU) 23.8 %.
# large-v3 brought nothing more there (19.5 %) but cost 2.6x as much.
FW_MODEL = "large-v3-turbo"
# The second server engine: the same weights as ``models.PARAKEET_SPEC``.
# The name is what ``/health`` reports as ``model`` (server-api.md, SA-8).
PARAKEET_MODEL = "parakeet-tdt-0.6b-v3-int8"
FW_BEAM_SIZE = 5
FW_BATCH_SIZE = 8

# Long recordings run through the GPU in windows of this length, each with
# faster-whisper's VAD. Between two windows the server can prioritize a
# dictation; the cuts lie at the quietest point in the search range.
# 120 s cost no WER compared to a single pass (19.9 %), only ~12 % time;
# 60 s already loses words at the cuts (21.7 %).
FW_WINDOW_SECONDS = 120.0
FW_CUT_SEARCH_SECONDS = 5.0


def load_faster_whisper(
    compute_type: str = "int8",
    num_threads: int = 4,
    device: str = "auto",
    model: str = FW_MODEL,
):
    """Loads faster-whisper as a batched pipeline (GPU, else CPU).

    Load once and reuse for many calls (server). The model is fetched from
    HuggingFace into the sttich cache the first time. ``int8`` runs on CPU
    and on Pascal GPUs; FP16 is uselessly slow on Pascal.
    """
    try:
        from faster_whisper import BatchedInferencePipeline, WhisperModel
    except ImportError as exc:
        raise ValueError(
            "Engine 'faster-whisper' is not installed: "
            "uv sync --extra faster-whisper (GPU additionally --extra gpu)"
        ) from exc

    whisper = WhisperModel(
        model,
        device=device,
        compute_type=compute_type,
        cpu_threads=num_threads,
        download_root=str(models_dir() / "faster-whisper"),
    )
    return BatchedInferencePipeline(whisper)


def _fw_windows(
    samples: np.ndarray,
    window_seconds: float = FW_WINDOW_SECONDS,
    search_seconds: float = FW_CUT_SEARCH_SECONDS,
) -> list[tuple[int, int]]:
    """Splits the audio into windows (sample indices), cut in the silence.

    Each cut lies in the quietest 100-ms frame of the last ``search_seconds``
    before the window boundary (RMS), so that it falls as far as possible
    into a speech pause instead of in the middle of a word.
    """
    sr = audio.TARGET_SAMPLE_RATE
    n = len(samples)
    window = int(window_seconds * sr)
    if n <= window:
        return [(0, n)]

    frame = sr // 10
    search = int(search_seconds * sr)
    windows: list[tuple[int, int]] = []
    start = 0
    while n - start > window:
        lo = start + window - search
        seg = samples[lo : start + window]
        frames = seg[: len(seg) // frame * frame].reshape(-1, frame)
        quietest = int(np.argmin(np.sqrt(np.mean(frames * frames, axis=1))))
        cut = lo + quietest * frame + frame // 2
        windows.append((start, cut))
        start = cut
    windows.append((start, n))
    return windows


def _fw_segments(fw_segments, offset: float = 0.0) -> list[TranscriptSegment]:
    """Splits faster-whisper segments at word pauses into fine segments.

    The batched pipeline yields one segment per block (up to 30 s, often
    several speakers). The speaker assignment needs finer pieces; those are
    provided by the word timestamps, split at pauses as with Parakeet.
    ``offset`` is the window start (seconds).
    """
    out: list[TranscriptSegment] = []
    for seg in fw_segments:
        words = list(seg.words or [])
        if words:
            parts = _segments_from_tokens(
                [w.word for w in words],
                [w.start for w in words],
                [w.end - w.start for w in words],
                offset=offset,
            )
            out.extend(p for p in parts if p.text)
        elif seg.text.strip():
            out.append(TranscriptSegment(
                start=offset + seg.start, end=offset + seg.end, text=seg.text.strip()))
    return out


def transcribe_faster_whisper(
    samples: np.ndarray,
    models: ModelPaths,
    language: str = "de",
    num_threads: int = 4,
    progress: Optional[ProgressFn] = None,
    on_block: Optional[Callable[[int, int], None]] = None,
    compute_type: str = "int8",
    pipeline=None,
    batch_size: int = FW_BATCH_SIZE,
    window_seconds: Optional[float] = FW_WINDOW_SECONDS,
    run: Optional[Callable[[Callable[[], list]], list]] = None,
) -> list[TranscriptSegment]:
    """Transcribes via faster-whisper (beam search, batched).

    The speech regions are found by faster-whisper's VAD, not by the
    Silero-VAD from sherpa: on the 5-min asset 19.9 % vs 25 % WER, because
    faster-whisper cuts out the silence between the regions from the 30-s
    blocks. ``models`` is not used here (signature like the other engines).

    ``pipeline`` takes a pipeline loaded with `load_faster_whisper`,
    otherwise one is loaded per call. ``window_seconds=None`` computes
    everything in a single pass. ``run`` executes each GPU step (one
    window); the server enqueues it in its queue.
    """
    del models
    sample_rate = audio.TARGET_SAMPLE_RATE
    if len(samples) < sample_rate // 10:
        return []
    if pipeline is None:
        pipeline = load_faster_whisper(compute_type=compute_type, num_threads=num_threads)

    windows = [(0, len(samples))] if window_seconds is None else _fw_windows(samples, window_seconds)
    total = len(windows)
    if on_block:
        on_block(0, total)

    segments: list[TranscriptSegment] = []
    for done, (i0, i1) in enumerate(windows, start=1):
        def _step(chunk: np.ndarray = samples[i0:i1]) -> list:
            generator, _info = pipeline.transcribe(
                chunk, language=language, beam_size=FW_BEAM_SIZE,
                batch_size=batch_size, word_timestamps=True,
            )
            return list(generator)  # decoding happens here, not before

        fw_segments = run(_step) if run else _step()
        segments.extend(_fw_segments(fw_segments, offset=i0 / sample_rate))
        if on_block:
            on_block(done, total)

    segments.sort(key=lambda s: s.start)
    if progress:
        progress(f"{len(segments)} speech segment(s) transcribed ({total} window(s), faster-whisper)")
    return segments


def transcribe_parakeet(
    samples: np.ndarray,
    models: ModelPaths,
    language: str = "de",
    num_threads: int = 4,
    progress: Optional[ProgressFn] = None,
    on_block: Optional[Callable[[int, int], None]] = None,
    pipeline=None,
    window_seconds: Optional[float] = FW_WINDOW_SECONDS,
    run: Optional[Callable[[Callable[[], list]], list]] = None,
) -> list[TranscriptSegment]:
    """The Parakeet step of the server (asr-engine.md, "Second engine").

    Keyword signature like ``transcribe_faster_whisper`` — the step contract
    of every server engine. ``pipeline`` IS the sherpa recognizer built at
    startup; without one the step falls back to ``_build_recognizer``
    (the pattern of ``transcribe_faster_whisper``; the server always
    passes one).

    ``window_seconds=None`` means ONE ``_decode_block`` pass over the whole
    array — that is how the file dictation and every block of the stream
    run; otherwise the windows of ``_fw_windows``, i.e. the shared window
    rule of both engines (meetings). Each window is exactly ONE
    ``run(step)`` so that the server's queue gets exactly one entry per
    step.

    ``language`` is accepted but not evaluated: v3 detects the language
    itself, and sherpas Transducer API has no language parameter.
    """
    del language
    sample_rate = audio.TARGET_SAMPLE_RATE
    if len(samples) < sample_rate // 10:
        return []
    if pipeline is None:
        pipeline = _build_recognizer(models, num_threads)

    windows = [(0, len(samples))] if window_seconds is None else _fw_windows(samples, window_seconds)
    total = len(windows)
    if on_block:
        on_block(0, total)

    segments: list[TranscriptSegment] = []
    for done, (i0, i1) in enumerate(windows, start=1):
        def _step(chunk: np.ndarray = samples[i0:i1], offset: float = i0 / sample_rate) -> list:
            return _decode_block(pipeline, chunk, offset)

        segments.extend(run(_step) if run else _step())
        if on_block:
            on_block(done, total)

    segments.sort(key=lambda s: s.start)
    if progress:
        progress(f"{len(segments)} speech segment(s) transcribed ({total} window(s), parakeet)")
    return segments


# Moonshine decodes per speech region; the VAD cuts longer regions.
# WHY (measured 2026-10-07, laptop): regions <= 15 s, complete text for
# dictation and meetings; Moonshine itself caps at ceil(duration * 6.5)
# tokens.
MOONSHINE_REGION_MAX_SECONDS = 15.0
MOONSHINE_MODEL = "moonshine-streaming-tiny-de"


def _build_moonshine(models: ModelPaths, num_threads: int):
    from . import moonshine

    return moonshine.load(models.moonshine_dir, num_threads=num_threads)


def _decode_moonshine_block(model, samples: np.ndarray, offset: float,
                            vad_model: str, num_threads: int) -> list[TranscriptSegment]:
    """Splits ONE block into regions via VAD and decodes each one individually.

    Each region becomes one segment with the VAD's times — Moonshine
    provides no token timestamps, so no finer splitting exists.
    """
    sample_rate = audio.TARGET_SAMPLE_RATE
    segments: list[TranscriptSegment] = []
    for start, end in _speech_regions(samples, vad_model, num_threads,
                                      MOONSHINE_REGION_MAX_SECONDS):
        chunk = samples[int(start * sample_rate):int(end * sample_rate)]
        text = model.transcribe(chunk)
        if text:
            segments.append(TranscriptSegment(start=offset + start, end=offset + end, text=text))
    return segments


def transcribe_moonshine(
    samples: np.ndarray,
    models: ModelPaths,
    language: str = "de",
    num_threads: int = 4,
    progress: Optional[ProgressFn] = None,
    on_block: Optional[Callable[[int, int], None]] = None,
    pipeline=None,
    window_seconds: Optional[float] = FW_WINDOW_SECONDS,
    run: Optional[Callable[[Callable[[], list]], list]] = None,
) -> list[TranscriptSegment]:
    """The Moonshine step of the server (asr-engine.md, "Third engine").

    Keyword signature and window rule like ``transcribe_parakeet``;
    ``pipeline`` IS the ``MoonshineModel`` loaded at startup. Within
    each window (or of the whole array when ``window_seconds=None``)
    the Silero-VAD cuts regions of at most
    ``MOONSHINE_REGION_MAX_SECONDS``.

    ``language`` is accepted but not evaluated: the model is German.
    """
    del language
    sample_rate = audio.TARGET_SAMPLE_RATE
    if len(samples) < sample_rate // 10:
        return []
    if pipeline is None:
        pipeline = _build_moonshine(models, num_threads)

    windows = [(0, len(samples))] if window_seconds is None else _fw_windows(samples, window_seconds)
    total = len(windows)
    if on_block:
        on_block(0, total)

    segments: list[TranscriptSegment] = []
    for done, (i0, i1) in enumerate(windows, start=1):
        def _step(chunk: np.ndarray = samples[i0:i1], offset: float = i0 / sample_rate) -> list:
            return _decode_moonshine_block(pipeline, chunk, offset, models.vad, num_threads)

        segments.extend(run(_step) if run else _step())
        if on_block:
            on_block(done, total)

    segments.sort(key=lambda s: s.start)
    if progress:
        progress(f"{len(segments)} speech segment(s) transcribed ({total} window(s), moonshine)")
    return segments


def transcribe_engine(
    samples: np.ndarray,
    models: ModelPaths,
    engine: str = "whisper",
    num_threads: int = 4,
    progress: Optional[ProgressFn] = None,
    on_block: Optional[Callable[[int, int], None]] = None,
    language: str = "de",
    compute_type: str = "int8",
) -> list[TranscriptSegment]:
    """Dispatches to the selected transcription engine."""
    if engine == "whisper":
        return transcribe_whisper(
            samples, models, language=language, num_threads=num_threads,
            progress=progress, on_block=on_block,
        )
    if engine == "faster-whisper":
        return transcribe_faster_whisper(
            samples, models, language=language, num_threads=num_threads,
            progress=progress, on_block=on_block, compute_type=compute_type,
        )
    if engine == "parakeet":
        return transcribe(
            samples, models, num_threads=num_threads, progress=progress, on_block=on_block,
        )
    raise ValueError(f"Unknown engine: {engine!r}")
