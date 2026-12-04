# Chunking: transcription during the recording

How a dictation stream is cut into blocks so the GPU can work while the user is
still speaking. Implemented in `sttich/stream.py`: the `Chunker` (finds block
boundaries) and the `StreamSession` (turns bytes into blocks, queues them,
assembles the result). `sttich/server.py` only wires them up.

## Contract

- **One stream in, one text at the end.** No partial results go to the client.
  Why: a live preview distracts while speaking and costs quality. Because the
  text is only needed after stop, the server never has to guess where a sentence
  ends.
- **Chunker:** receives the recording in pieces of any size (`feed`), emits every
  block as soon as it is settled, and returns the rest with `finish()`. Input is
  float32, 16 kHz, mono (`audio.TARGET_SAMPLE_RATE`).
- **A block is `(offset, samples)`**, where `offset` is the index of its first
  sample in the recording. **The blocks tile the recording without gaps and
  without overlap**; a segment's time is `offset / 16000` plus its time within
  the block.
- **The VAD is a parameter**, so tests can plug in a fake and never load a
  model. In production it is sherpa's Silero VAD with the values from
  `transcribe._build_vad` (threshold 0.5, min_silence 0.5 s, min_speech 0.25 s).
  The chunker buffers towards the VAD in units of its `window_size` (like
  `_speech_regions`); otherwise the result would depend on how the input was
  split after all (BS-1). The VAD's own `max_speech_duration` (180 s) is no
  substitute for BS-3.

### The five points of the VAD interface

Users of the VAD may touch exactly these five points and nothing else (checked
against sherpa-onnx 1.13.2, identical to `transcribe._speech_regions`):

1. `vad.config.silero_vad.window_size` (int, 512 in production = 32 ms at 16 kHz)
2. `vad.accept_waveform(samples)` with exactly `window_size` float32 samples
3. `vad.empty()`
4. `vad.front` with `.start` (ABSOLUTE sample index in the stream) and `.samples`
5. `vad.pop()`

Not used: `flush()`, `reset()`, `is_speech_detected`, `current_segment`.
Why: every fake has to support exactly these points. If the list grows, the fake
grows with it, and at some point the test checks the fake instead of the code.
What every fake promises, like sherpa: regions arrive in stream order, are
disjoint, and a region is only reported after its end has been fed.

### StreamSession

- Takes bytes (PCM s16le) in any split, even in the middle of a sample, converts
  them to float32, feeds the chunker, hands every finished block to the GPU
  queue immediately with dictation priority (`server-api.md`), and assembles
  the results in block order at the end.
- **`PCM s16le → float32` is a division by 32768** (`int16 / 32768.0`, little
  endian explicitly). Checked against ffmpeg 9.0.1: `-f s16le` to `-f f32le`
  gives exactly the floats of `/32768.0` for −32768, −1, 0, 1, 16384, 32767, and
  not those of `/32767.0`. Why: `audio.decode` reads files through ffmpeg; only
  with the same factor is the stream numerically the same audio as the file, and
  only then may stream WER be compared with the file reference values. Half a
  sample at the end of a piece is not a sample: the single byte waits for the
  next piece (SS-2).
- **The reverse direction `float32 → PCM s16le` MUST clip:**
  `np.clip(np.rint(x * 32768.0), -32768, 32767).astype("<i2")`. The bare cast
  `(x * 32768).astype("<i2")` turns 1.0 into −32768 and 1.5 into −16384 without
  any warning, and m4a and mp3 really do decode beyond 1.0. With the clip the
  round trip is bit-identical to `pcm_s16le_to_float32` for all 65536 int16
  values. Without it single samples flip sign, nothing turns red, and only the
  WER gets worse. This applies to everyone who writes PCM
  (`scripts/server_eval.py --mode stream`, the dictation client). The
  bit-identity over all int16 values proves "stream == file"; the guard against
  the cast is carried by values with magnitude above 1.0.
- **The seam to the queue is `submit(samples) -> Future`**, a function that
  queues the block and returns immediately. The caller binds the priority
  (dictation, 0) and the decoding; the session does not. The session uses
  exactly two points of the `Future`: `.cancel()` and `.result()`. Aborting
  (SS-3) IS `cancel()`: a block that has not started is cancelled and skipped by
  the worker, a running one is not (`cancel()` returns False), and `result()`
  then raises `CancelledError`.
- **A StreamSession has exactly ONE consumer.** `feed()`, `finish()` and
  `abort()` come from the same request handler and never concurrently; abort
  comes from its error path. No lock; the state is one word
  (open | finished | aborted). Why: a `feed()` that queues during an `abort()`
  would survive the abort and silently break SS-3. Anyone who changes this
  (several readers, a timeout task, an own thread) needs more than a state word.
- **Every session needs its OWN chunker with its own VAD.** The sherpa VAD is
  stateful; two sessions sharing one VAD would see each other's regions. That is
  the real reason the chunker is passed in. Cost: `build_vad()` takes 12–31 ms,
  `chunker.feed()` of a 100 ms piece 0.55 ms CPU. Affordable per request, but CPU
  work, so it belongs in the thread pool (`server-api.md`).

## Cut rule

- **`BLOCK_SECONDS = 28`: no block is longer.** Why: Whisper sees 30 s at a time
  (the same margin as `WHISPER_BLOCK_SECONDS`). The wait after stop is then at
  most the compute time of one block, about 0.7 s on a GTX 1080.
- **The cut falls in the last pause before the 28 s mark that the VAD has
  confirmed, at its midpoint.** Confirmed means the VAD has already reported the
  end of the speech region. Why: block boundaries in speech pauses cost nothing,
  cuts in the middle of speech do (60 s windows: 21.7 % against 19.9 % WER).
- **Only the pause before the first region and the pauses between two reported
  regions are confirmed; there is never a cut behind the last reported region.**
  Why: if the VAD reports a region late, a "silence horizon" behind it would
  reach into speech that has already started but is not yet reported, and the
  cut would land in the middle of a word (BS-4). Price: blocks come out shorter
  than 28 s.
- **Each confirmed pause yields at most ONE cut. In the pause in which a block
  BEGINS, the cut falls at its END** (at the start of the next speech), not at
  the midpoint of what is left. Why: otherwise every block halved the rest of
  the same pause again. With regions 0–8 s / 10–18 s / 20–139 s this produced 20
  blocks instead of 7, down to a single sample, while 25 s of audio stayed
  uncut. Dropping the pause entirely does not work either: then only the
  emergency cut would remain, and it would fall in the middle of the long
  speech. Price: occasionally a block of pure silence (see the 100 ms rule in
  `asr-engine.md`).
- **No confirmed pause in the block (continuous speech over 28 s): cut in the
  quietest 100 ms frame of the last 5 s**, like `_fw_windows`
  (`FW_CUT_SEARCH_SECONDS`).
- **A block is emitted as soon as the fed input reaches 28 s past its start**,
  not only at `finish()`. Only then does the GPU compute during the recording.

## Decoding

- **Every block goes unchanged through
  `transcribe_faster_whisper(..., window_seconds=None)`**, i.e. with
  faster-whisper's own VAD, which removes the silence inside the block
  (`asr-engine.md`). The sherpa VAD only decides WHERE to cut, never WHAT is
  decoded. Why: when the model was given `clip_timestamps` from the sherpa VAD,
  it saw concatenated audio and lost words (24.6 % against 19.9 % WER).
- **With `--engine parakeet` every block goes through the Parakeet step
  unchanged and in ONE pass** (`asr-engine.md`, "Second engine"). Cut rule,
  block boundaries and all invariants below do not depend on the engine. Blocks
  of pure silence under 100 ms are dropped silently by both engines.

## Acceptance measurement

The chunker was accepted against the long meeting recording (1:52 h, about
19,000 words): stream the recording in 100 ms pieces through the chunker,
decode every block as above, and in the same run measure the baseline without
the chunker. WER always with the normalization from `scripts/tr_eval.py`.
Abort criterion: more than +0.5 points WER against the baseline. The 5-minute
recording varies by 2–3 points depending on where blocks fall and is only a
sanity check.

## Invariants

Property-based tests pin these (`tests/test_stream_*.py`).

| ID | Statement |
|---|---|
| BS-1 | For every input and every split into feed pieces the chunker produces the same block sequence (same offsets, same samples). |
| BS-2 | The concatenation of all blocks including the rest from `finish()` equals the input; each block's offset is the sum of the block lengths before it. |
| BS-3 | No block is longer than `BLOCK_SECONDS`. |
| BS-4 | If a confirmed pause lies before the block boundary, the cut falls in such a pause and never in a speech region. |
| BS-5 | Every block except the last is emitted as soon as the fed input reaches `BLOCK_SECONDS` past its start, not only at `finish()`. |
| BS-6 | The cut of a due block lies in a confirmed pause if there is one between block start and mark, otherwise in the middle of the quietest 100 ms frame of the last `CUT_SEARCH_SECONDS` before the mark; always block start < cut ≤ mark. |
| BS-7 | The pause list is exactly the maximal silence intervals before and between reported regions: (0, start of first region) if that start is > 0, and (end_i, start_i+1) for each neighbouring pair with end_i < start_i+1. None empty, none overlapping, none behind the last region. |
| BS-9 | The VAD receives every window exactly once, in stream order, without gaps, always exactly `window_size` samples. |
| SS-1 | For every block sequence and every completion order of the queue, the session result is the concatenation of the block results in block order, each timestamp shifted by its block's offset. |
| SS-2 | For every body and every split into byte pieces, even mid-sample, the session gives the same result as for the body in one piece. |
| SS-3 | After a session is aborted, none of its not-yet-started blocks remains in the queue, and its result is never delivered. |
| SS-4 | Every block is queued exactly once, within the `feed` or `finish` call that receives it from the chunker, never only at the end. |
| SS-5 | After `abort()`, every `feed()` and `finish()` raises `SessionAborted`; after `finish()`, every further `finish()` and `feed()` raises `RuntimeError`; `abort()` is idempotent and allowed before the first `feed()`. |
| SS-6 | `bytes_fed` is the sum of the piece lengths including a waiting half sample, and `audio_seconds` is `(bytes_fed // BYTES_PER_SAMPLE) / sample_rate`. The 413 and 400 responses of the stream endpoint depend on these two numbers. |
| SS-7 | The segment list the queue handed out is unchanged after `finish()`; every shifted segment is a new object. Why: an in-place shift applied twice would be invisible in the WER; only the timestamps in `verbose_json` would be wrong. |

BS-8 and BS-10 were proposed and rejected (state of the code rather than
behaviour); the IDs stay unused.
