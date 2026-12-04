# ASR engines

How speech becomes text: the engines, their decoding settings, the windowing of
long recordings, and the start-time switches of the server. Implemented in
`sttich/transcribe.py` (decoding), `sttich/moonshine.py` (Moonshine decoding
loop), `sttich/models.py` (downloads and paths) and the `Engine` class in
`sttich/server.py` (loading at start).

The server has three engines:

| Engine | Runs on | Use |
|---|---|---|
| `faster-whisper` (default) | GPU or CPU | best quality; meetings and dictation on a GPU server |
| `parakeet` | CPU only | dictation on machines without a GPU |
| `moonshine` | CPU only | low-RAM fallback (about 250 MB) |

The CLI `sttich` has its own `--engine` switch with different values
(`whisper|parakeet|faster-whisper`, dispatched by `transcribe_engine`). The two
switches share a name but not their value set; merging them would be a
decision, not a cleanup. The server uses only two pieces of the CLI's sherpa
path: the loader `_build_recognizer` and the block decoder `_decode_block`.

## Model and decoding (faster-whisper)

- **Model `large-v3-turbo`, beam 5, `BatchedInferencePipeline`, batch 8.**
  Why: on the 5-minute test recording 19.9 % WER in 7.6 s; `large-v3` reached
  19.5 % at 2.6 times the time; greedy decoding costs 5 points (24.4 %).
- **`compute_type` is a runtime switch, default `int8`.** Runs on the CPU and on
  Pascal GPUs (GTX 1080, sm_61). FP16 is practically unusable on Pascal.
- **The model is loaded once and reused** (`load_faster_whisper`). On first use
  it is downloaded from HuggingFace to
  `~/.cache/sttich/models/faster-whisper/`.
- **Inputs shorter than 100 ms are dropped SILENTLY**: with fewer than
  `sample_rate // 10` samples (1600 at 16 kHz) the step returns `[]`, without an
  error or a log line. This is a property of every engine and affects every
  caller that sends short pieces. The chunker may emit blocks of pure silence
  (`chunking.md`); anyone who decodes short pieces must count and report them,
  otherwise words go missing that nobody can explain.

## Speech regions (VAD)

- **faster-whisper's own VAD, not sherpa's Silero VAD.** Why: faster-whisper
  removes the silence between regions from its 30 s blocks. With
  `clip_timestamps` from the sherpa VAD the model gets concatenated audio and
  loses words: 24.6 % (no margin) or 25.1 % (0.4 s margin) against 19.9 %.
- Diarization keeps its own VAD (`diarization.md`). Two ONNX runtimes in one
  process (sherpa-onnx and the onnxruntime that faster-whisper brings) work fine
  on Linux, also in parallel.

## Segments

- **Word timestamps on; segments split at word gaps > 0.7 s**
  (`GAP_THRESHOLD_SECONDS`, the same splitter as for Parakeet). Why: the batched
  pipeline returns one segment per block (up to 30 s, often several speakers);
  speaker assignment needs finer pieces. Costs no measurable time.

## Windows for long recordings

- **120 s windows, cut at the quietest 100 ms frame of the last 5 s**
  (`FW_WINDOW_SECONDS`, `FW_CUT_SEARCH_SECONDS`). Why: between two windows the
  server can run a dictation first. 120 s windows cost no WER compared with a
  single pass (19.9 %) and about 12 % time; 60 s windows lose words at the cuts
  (21.7 %).
- Dictations run in a single pass (`window_seconds=None`).
- The general rule behind it: **block boundaries in speech pauses cost nothing,
  cuts in the middle of speech do.** Anyone who changes block formation measures
  again.

### The window rule, precisely

This is the windowing of both the faster-whisper and the Parakeet meeting path
(`_fw_windows`).

- Window `W = int(window_seconds · 16000)` samples, search range
  `S = int(FW_CUT_SEARCH_SECONDS · 16000)`, frame `F = 16000 // 10 = 1600`
  samples (100 ms).
- If `n ≤ W`, the whole array is exactly ONE window `(0, n)`.
- Otherwise, while `n − start > W`: the search range is `[lo, start + W)` with
  `lo = start + W − S`, split into whole frames from its START `lo` (a remainder
  shorter than a frame does not count). The quietest frame is the one with the
  smallest RMS; on equal RMS the EARLIEST. The cut is `lo + i · F + F // 2`, the
  middle of that frame. The window ends at the cut and the next begins there.
  The rest is the last window and may be shorter.
- Windows are `(start, end)` sample indices, without gaps from 0 to `n`.
- **Valid range:** `0.1 s ≤ search_seconds ≤ window_seconds`. Outside it
  `_fw_windows` is undefined (an empty frame list makes `np.argmin` raise
  `ValueError`). Production callers always pass the module constants (120.0 and
  5.0), so only a test generator can reach the edge. Extending the range is a
  decision to record here, not in a test.
- Why the rule is written out: AE-8 needs a reference implementation that is NOT
  `_fw_windows`. **Numerical trap:** a frame of exact zeros has RMS 0; a bug that turns
  `frames * frames` into `frames / frames` produces `nan`, and `np.argmin` picks
  the first `nan`. That bug is only visible with energy sequences WITHOUT exact
  zeros (0.0001 instead of 0.0).

## Dependencies (pinned in `pyproject.toml` / `uv.lock`)

- Extra `faster-whisper`: `faster-whisper==1.2.1`, `ctranslate2==4.8.1`.
- Extra `gpu`: `nvidia-cublas-cu12==12.6.4.1`, `nvidia-cudnn-cu12==9.5.1.17`.
  Why: the cu126 releases still ship Pascal kernels; PyTorch from cu128 and
  CUDA 13 no longer do. No upgrade without a measurement on a Pascal card.
- CTranslate2 finds cuBLAS/cuDNN from the wheels only via `LD_LIBRARY_PATH`
  (`site-packages/nvidia/{cublas,cudnn}/lib`), plus the directory with
  `libcuda` (on NixOS `/run/opengl-driver/lib`). The caller sets this (service
  unit, wrapper script), not the code (`operations.md`).
- Extra `moonshine`: `onnxruntime==1.30.0`, the same version faster-whisper
  pulls in anyway.
- Python exactly 3.11 (`requires-python`).
- **`sttich/transcribe.py` stays cheap to import.** At module level there are
  only `dataclasses`, `typing`, `numpy` and the own modules `audio`/`models`;
  sherpa-onnx and faster-whisper are imported inside the functions that need
  them. That is why `sttich/stream.py` can take constants and `_build_vad` from
  there without any test seeing a model or a GPU. A top-level engine import
  would make every test in the project expensive.

## Device and deployment

- **The device is a server start switch: `--device auto|cuda|cpu`, default
  `auto`**, passed to `load_faster_whisper(device=…)`, i.e. to CTranslate2
  (`auto` takes CUDA if `libcuda` and the cu12 wheels are present, otherwise the
  CPU). A GPU server needs no switch; a laptop says `cpu` explicitly, because
  `auto` on a machine with a small graphics card would silently load there.
  `/health.device` shows what applies.
- **The same decoding on every device** (AE-1): model, beam, batch, word
  timestamps and windows do not depend on the device; the switch only reaches
  the loader. Why: the 5 points between beam 5 and greedy apply on the CPU just
  the same. Anyone who wants to decode differently there for speed measures it
  (`scripts/fw_eval.py --beam`) and changes this document, never via a device
  branch.
- **`compute_type int8` on the CPU as well.** CTranslate2 computes int8 on x86
  via AVX2; VNNI speeds it up but is not required. Without AVX2 CTranslate2
  falls back to slow kernels.
- **`--threads` are CTranslate2's `cpu_threads` on the CPU**, and at the same
  time the threads of the sherpa VAD per stream session and of diarization. One
  value for everything until a measurement asks for a split.
- **Library internals are guarded differently in the SERVICE than in the
  MEASUREMENT TOOL.** The chain `pipeline.model.model.device` is internal to
  faster-whisper 1.2.1 and is read in two places: in `Engine.__init__` WITHOUT a
  `getattr` fallback, in `scripts/fw_eval.py:device_line` WITH the fallback
  `unknown`. In the service an "unknown" in `/health` would satisfy the field
  list of SA-3 but not its meaning ("device names the device the model computes
  on"); if the chain breaks on an upgrade, the START should fail. In a
  measurement an abort is the more expensive error, so only that one line may
  become vague.
- **`Engine` takes loader and model paths as parameters** (same pattern as
  `run`, `transcribe_fn`, `pipeline`): only then can a test check, without a
  model, network or cache, what a start configuration reaches and what it does
  not. The assembly itself (`download`, `resolve_paths`, warm-up) stays small
  and untested on purpose (`testing.md`).
- The first start downloads: `models.download([])` fetches VAD and embedding
  from GitHub, `load_faster_whisper` the CT2 model from HuggingFace
  (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`, 1.6 GB) into
  `~/.cache/sttich/models/faster-whisper/`; after that it runs offline
  (`operations.md`).

## Second engine: Parakeet via sherpa-onnx

- **Why a second engine.** On a laptop CPU (i5-1245U, 4 threads)
  `large-v3-turbo` int8 beam 5 runs at RTF ~1.0–1.5: the stream cannot keep up
  during the recording. Parakeet TDT 0.6B v3 int8 (the weights of
  `models.PARAKEET_SPEC`) runs at RTF ~0.15–0.2 with 1.4 GB RAM and loads in
  2–3 s. It does NOT replace turbo: GPU servers and meetings stay with
  faster-whisper.
- **The switch: `sttich-server --engine faster-whisper|parakeet|moonshine`,
  default `faster-whisper`.** `choices` like `--device`: a typo ends with exit
  code 2 instead of silently landing somewhere.
- **Bound at start in `Engine`, NEVER as a branch in `create_app`**
  (`server-api.md`, "The engine choice does not change the interface"). The
  engine choice reaches exactly two places: WHICH loader is called with WHICH
  arguments, and WHICH step is bound in `dictate`, `transcribe_meeting` and
  `_block_submitter(transcribe_fn=…)`. Everything else is the same object for
  every engine: `GpuQueue` (one worker, dictation 0 before meeting 1; on the CPU
  it is simply the one compute worker), `StreamSession`, `Chunker`, sherpa VAD,
  endpoints, limits. Why: one backend for both cases; another engine is another
  loader and another step, not another server.
- **The step contract** applies to EVERY server engine: a function in
  `sttich/transcribe.py` that the server calls with exactly these keywords:
  `language=`, `num_threads=`, `pipeline=`, `window_seconds=`, `run=` (plus
  `on_block=` for meetings). It returns `list[TranscriptSegment]` with times
  relative to the array passed in (window start added). `pipeline` is the object
  loaded at start (the pipeline for faster-whisper, the recognizer for
  Parakeet). `window_seconds=None` means ONE pass over the whole array;
  otherwise windows per `_fw_windows(samples, window_seconds)`. Every window is
  exactly ONE `run(step)`, i.e. one queue entry. `num_threads` is dead in the
  server (a pipeline is always passed) but stays in the signature.
- **Parakeet loader: `transcribe._build_recognizer(paths, num_threads)`, exactly
  once at start.** sherpa-onnx 1.13.2, `OfflineRecognizer.from_transducer` with
  `decoding_method="greedy_search"` (mandatory: `modified_beam_search`
  hallucinates with Parakeet TDT), `model_type="nemo_transducer"`,
  `provider="cpu"`. Of the start configuration ONLY `num_threads` (= `--threads`)
  reaches it. Model files: `sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8`
  (`encoder/decoder/joiner.int8.onnx` + `tokens.txt`, about 640 MB as tar.bz2
  from the sherpa-onnx releases on GitHub), downloaded at first start via
  `models.download(["parakeet"])`. **No warm-up**: sherpa builds its ORT sessions
  in the constructor.
- **Parakeet only computes on the CPU.** `--engine parakeet` with
  `--device cuda` fails at start BEFORE any loader runs; `auto` and `cpu` both
  mean cpu. `/health.device` is the constant `cpu` (true by construction, not
  read from a library chain). Likewise `--compute-type` other than `int8` fails
  at start: the int8 is baked into the weights, and a start switch without
  effect must not pass silently. `/health.model` is `parakeet-tdt-0.6b-v3-int8`.
- **Decoding: every file dictation and every stream block in ONE
  `_decode_block` pass** (`create_stream` → `accept_waveform(sample_rate,
  samples)` → `decode_stream` → `result`), re-segmented at token gaps over
  `GAP_THRESHOLD_SECONDS`. Why one pass: Parakeet needs context; micro-fragments
  cost language detection and numbers. Meetings with Parakeet run in 120 s
  windows (`_fw_windows`; the ONNX export breaks beyond about 5 minutes). That
  works but comes with no WER promise.
- **The recognizer interface is exactly four points:**
  `recognizer.create_stream()`, `stream.accept_waveform(sample_rate, samples)`,
  `recognizer.decode_stream(stream)`, and `stream.result` with `.text`,
  `.tokens`, `.timestamps` and, optionally via `getattr`, `.durations`. Same
  discipline as the VAD (five points, `chunking.md`) and the Future (two).
- **Inputs under 100 ms return `[]` without a decode call**, the same threshold
  as faster-whisper, so both engines react the same way to the chunker.
- **`language` is not evaluated by Parakeet.** v3 detects the language itself
  (25 languages), and sherpa's transducer API has no language parameter. The
  endpoint still accepts `language` and mirrors it in `verbose_json.language`.
  Risk: a German dictation with English technical terms can get single
  segments in English.
- **The rejection comes before ASSEMBLY, not just before the loader.**
  `models.download()` and `models.resolve_paths()` are not loaders, and the
  ~640 MB hang on exactly them. A failed start (`--engine parakeet --device
  cuda`, `--compute-type` other than `int8`, an engine name outside `ENGINES`)
  must fail BEFORE either function runs. The order in the constructor is
  behaviour here, not style (AE-6).
- **`--compute-type` deliberately has NO `choices`.** The Parakeet rejection
  therefore checks `!= "int8"` and is NOT an allow-list: otherwise `INT8` or
  `Int8` would pass silently and a start switch without effect would be back.
  The rule applies to every future conflict between a switch with `choices`
  and a free string.
- **`self.pipeline` holds a RECOGNIZER for Parakeet, not a pipeline.** The name
  stays so `_block_submitter` and the step contract stay unchanged. The trap:
  anyone who reads `pipeline.model.model.device` (faster-whisper internals)
  crashes with Parakeet. Today there is exactly ONE such place, in the
  faster-whisper branch of the constructor.
- **Two loader seams are two ways into the network.** A test that passes only
  ONE fake lets the other become real, and a real loader in a test means 1.6 GB
  from HuggingFace or 640 MB from GitHub. A test over an engine choice therefore
  checks on BOTH sides that the log of the OTHER loader is empty (AE-5).

## Third engine: Moonshine Tiny-de via plain onnxruntime

Everything from "Second engine" applies; only the differences are listed here.

- **Why.** A local fallback for machines with little RAM (8 GB laptops).
  Measured in the same process with the sherpa VAD: Moonshine Streaming Tiny-de
  ~220–245 MB max RSS, RTF ~0.04; Parakeet under the same conditions
  ~1.0–1.1 GB, RTF ~0.13. Dictation quality with a close microphone is usable
  (technical terms are right; filler words and spelled-out numbers remain);
  meetings around a table are clearly weaker than with Parakeet. Rejected during
  evaluation: Moonshine Small-de (more RAM, hallucinates "Vielen Dank."),
  Canary-180M-Flash (silently stops on pieces longer than about 15 s).
- **Runtime: plain onnxruntime, not sherpa-onnx.** sherpa-onnx supports only
  Moonshine tiny/base WITHOUT streaming; the German models exist only in the
  streaming architecture (frontend, encoder, adapter, cross_kv, decoder_kv).
  The model ships as five ONNX graphs in ORT format. The decoding loop lives in
  `sttich/moonshine.py` (following upstream
  `core/moonshine-streaming-model.cpp`: one segment at a time, greedy until EOS
  or `ceil(duration · 6.5)` tokens). Untested on Windows.
- **Model:** `models.MOONSHINE_SPEC`, the quantized `.ort` files from
  `download.moonshine.ai/model/tiny-streaming-de/quantized_26_08_24` (8 files,
  ~32 MB, download type `files`), into
  `~/.cache/sttich/models/moonshine-tiny-streaming-de-26_08_24/`.
  License: assumed MIT like the weights on HuggingFace; check before
  redistributing.
- **Step `transcribe.transcribe_moonshine`, same contract as every server
  engine.** Inside every window (or the whole array with `window_seconds=None`)
  the Silero VAD cuts regions of at most `MOONSHINE_REGION_MAX_SECONDS` = 15 s;
  each region is ONE `TranscriptSegment` with the VAD's times (Moonshine has no
  token timestamps). Why 15 s: complete text for both dictation and meeting in
  the evaluation. Loader `transcribe._build_moonshine(paths, num_threads)`,
  exactly once at start, seam `Engine(moonshine_loader=…)`.
- **CPU and int8 only, like Parakeet** (`server.CPU_ENGINES`). `/health.model`
  is `moonshine-streaming-tiny-de`, `device` the constant `cpu`. No warm-up.
  `language` is accepted and ignored (the model is German).
- **Server engine only.** The CLI does not know `moonshine`;
  `models.installed_engines()` leaves it out (`SERVER_ONLY_ENGINES`) so the
  CLI's friendly fallback never picks it.

## Reference measurements

### GPU (GTX 1080, int8)

| Recording | WER | Time |
|---|---|---|
| 5-minute recording (4 speakers, far field) | 19.9 % | 7.6 s |
| Long meeting (1:52 h, 3 speakers) | 20.3 % | 193 s incl. diarization |

### CPU

| Machine | Configuration | Recording | Time | RTF | WER |
|---|---|---|---|---|---|
| Desktop (Ryzen 5 3400G, 4 cores/8 threads, AVX2 without VNNI) | faster-whisper `--device cpu --threads 8`, int8, beam 5 | 5 min | 183 s | 0.61 | 21.8 % |
| Laptop (i5-1245U, 4 threads) | faster-whisper int8, beam 5 | 54 s dictation | — | ~1.0–1.5 | — |
| Laptop | Parakeet, `fw_eval.py --engine parakeet --threads 4`, 120 s windows, max RSS 2.8 GB | 5 min | 61.7 s | 0.21 | 30.5 % |
| Laptop | Parakeet through the chunker (17 blocks, 0.25–25.9 s) | 5 min | 49.8 s | 0.17 | 28.8 % |
| Laptop | Parakeet, `server_eval.py --mode stream` against the running service, real-time pacing | 20 s / 1 min / 5 min | stop to text 4.8 s / 2.2 s / 1.9 s | — | 29.6 % (5 min) |

How to read these numbers:

- On the 5-minute meeting recording (far field, four speakers) Parakeet is 7–9
  points above turbo. That is the known price; meetings stay with turbo on the
  GPU. For dictation the difference was unremarkable in daily use.
- The chunker costs nothing with Parakeet (−1.7 points against 120 s windows).
- The 4.8 s for the 20 s excerpt is not an outlier: under 28 s the chunker often
  finds no cut, so the whole excerpt is ONE block computed after stop. From about
  1 minute on, stop-to-text stays around 2 s (at most one block).
- The service peaked at 1.36 GB during a 5-minute stream: the blocks bound the
  input length, so memory does not grow with the dictation.
- **The same int8 model is not equally accurate on the CPU**: 1.9 points WER
  more, because CTranslate2's int8 kernels differ between x86 and CUDA. On the
  CPU both time AND WER are the question.
- **`--beam 1` is not "greedy".** The switch sets `beam_size`; `best_of` stays
  5. A `--beam 1` run is greedy normally but samples 5 candidates on a
  temperature fallback. Comparing it with the greedy figure compares two
  different things.
- **Two CPUs are not two points on the same curve.** CTranslate2 computes int8
  via oneDNN on AMD and via MKL on Intel. A CPU series is valid per machine.
- **The CPU cap is part of the measurement condition** (`testing.md`): these
  runs went through `scripts/test-run.sh` with a CPU quota and `nice 15`.
  Anyone who lifts it measures something else and says so.

## Invariants

| ID | Statement |
|---|---|
| AE-1 | For every start configuration (device in {auto, cuda, cpu}, compute_type, threads) of faster-whisper, every dictation (the file and every stream block) is decoded in one pass (`window_seconds=None`) and every meeting in windows of `FW_WINDOW_SECONDS`, always with `FW_MODEL`, `FW_BEAM_SIZE`, `FW_BATCH_SIZE`, word timestamps and the given language. The start configuration reaches only the loader (device, compute_type, cpu_threads), never the decode call. |
| AE-4 | For engine=parakeet (threads, device in {auto, cpu}) every dictation is decoded in exactly one decode call over the whole array and every meeting in `_fw_windows` windows; each decode call is exactly one queue entry (dictation priority for file and block, meeting priority per window) on the ONE recognizer built at start; every segment is shifted by the window start and split at token gaps over `GAP_THRESHOLD_SECONDS`; inputs under `sample_rate // 10` samples return `[]` without a decode call; device, compute_type and language reach neither loader nor decode call. |
| AE-5 | Without `--engine` the engine is faster-whisper; with faster-whisper the loader call is exactly `loader(compute_type=…, num_threads=…, device=…)` and the decode log is unchanged (AE-1), and the Parakeet loader is never called; with parakeet the Parakeet loader is called exactly once and the faster-whisper loader never; parakeet with device=cuda or compute_type ≠ int8 fails before any loader; an `--engine` value outside the set ends with exit code 2. |
| AE-6 | For every rejected start configuration (engine outside `ENGINES`; a CPU engine with device=cuda or compute_type ≠ "int8") the start fails, and NEITHER loader NOR `models.download()` NOR `models.resolve_paths()` has been called; when model paths are passed in (`paths is not None`), `download()` and `resolve_paths()` are never called. |
| AE-7 | The step contract holds for EVERY server engine: `window_seconds=None` means exactly ONE `run(step)` with one decode pass over the whole array; otherwise exactly one `run(step)` per `_fw_windows` window, without gaps and in order; `len(samples) < sample_rate // 10` returns `[]` without a decode call AND without `run(step)`; every segment time is relative to the array passed in, window start added. |
| AE-8 | For every input and every window length `_fw_windows` returns adjacent windows without gaps over the whole array, the first starting at 0 and the last ending at `len(samples)`, none longer than `window_seconds`; an array of at most `window_seconds` is exactly ONE window; every cut lies in the middle of the QUIETEST 100 ms frame of the last `FW_CUT_SEARCH_SECONDS` before the window boundary. Oracle: a reference implementation of the rule above, not `_fw_windows`. |
| AE-9 | `_segments_from_tokens` cuts exactly where the gap between two consecutive timestamps is STRICTLY greater than `gap_threshold` (equal: no cut); segments are gap-free in token order, contain every token exactly once; `offset` is added to every time. This splitter carries the segmentation of both GPU and CPU engines, and speaker assignment depends on its boundaries. |
| AE-11 | For engine=moonshine the step contract of AE-7 holds literally, including its edge: exactly `sample_rate // 10` samples are decoded, fewer return `[]`. For every window `_decode_moonshine_block` calls the VAD exactly once, with exactly that window's samples, `models.vad` from the given `ModelPaths`, the call's `num_threads` and `MOONSHINE_REGION_MAX_SECONDS`. |

AE-2, AE-3 and AE-10 are unused (AE-10 covered the CLI-only `_pack_blocks` and
was rejected: that path is deliberately untested).
