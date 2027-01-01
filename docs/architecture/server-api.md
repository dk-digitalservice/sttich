# Server API

`sttich-server`: endpoints, request flow inside the server, the glossary and
the candidate endpoints. Implemented in `sttich/server.py`. Operations (start
lines, files, permissions) are in `operations.md`.

## Endpoints

- **`POST /v1/audio/transcriptions`: dictation, OpenAI-compatible.** Fields
  `file`, `language` (default `de`), `response_format` = `json` (`{"text"}`),
  `text` or `verbose_json` (with `segments`, `duration`, `processing_seconds`).
  `model`, `prompt` and `temperature` are accepted and ignored so OpenAI
  clients do not fail. There is one model with fixed settings.
- **`POST /v1/audio/stream`: dictation as a stream.** Body: raw PCM s16le,
  16 kHz, mono, chunked or with `Content-Length`; any split is fine, even in
  the middle of a sample. Query: `language` (default `de`), `response_format`
  as above. The server transcribes block by block while the upload is still
  running (`chunking.md`) and answers once, when the body ends, in the same
  format as `/v1/audio/transcriptions`; `processing_seconds` is the time from
  the end of the body to the response, `duration` is the audio length of the
  body. No diarization. Both dictation endpoints share the response formatting
  in EXACTLY ONE place in the code.
- **`POST /v1/jobs`: meeting.** Fields `file`, optional `speakers`, `date`
  (YYYY-MM-DD), `prefix`, `language`. Response 202 with the job status.
- **`GET /v1/jobs`, `GET /v1/jobs/{id}`:** status and progress (transcription in
  windows, diarization in embeddings).
- **`GET /v1/jobs/{id}/result`:** Markdown like the CLI (`sttich/output.py`),
  with `?format=json` the segments with speakers. 409 while the job runs.
- **`DELETE /v1/jobs/{id}`**, **`GET /health`**, Swagger UI at `/docs`.
- **Glossary endpoints** under `/v1/glossary` (section "Glossary maintenance").
- Input: anything ffmpeg decodes (wav, flac, opus/ogg, m4a, mp3). Why: Opus at
  24 kbit/s is 17 times smaller than WAV and just as fast on the server side.

### Fields of the job status

`SA-6` makes these a contract; tests read them from HERE as literals, never
from the code.

- `id` (12 hex characters), `status` (`queued | running | done | error`),
  `filename`, `audio_seconds` (1 decimal, `null` before decoding),
  `progress` with `transcription` and `diarization`, each `{done, total}` (both
  0 while nothing has been computed).
- `created`, `started`, `finished` as ISO 8601 strings with second resolution
  in **UTC** (`null` until the moment has happened), `seconds`
  (`finished − started`, 1 decimal, otherwise `null`), `error` (`null` or
  `Type: message`).
- `GET /v1/jobs` is the list of these objects, ascending by `created`.
- Expiry: a job whose CREATION is longer ago than `JOB_TTL_SECONDS` (24 h,
  module constant) answers 404 on both GETs.
- Why UTC: the client reading the status does not know the server's time zone;
  a string without offset will be misread eventually.
- **UTC applies to the job STATUS, not to the meeting DOCUMENT.** The Markdown
  front matter of the meeting document stays in LOCAL time: it is a document
  for people at the same place, not a field for a client.

## Flow inside the server

- **One loaded model for all requests.** `GPU_WORKERS` worker threads serve the
  GPU from a priority queue (`GpuQueue`): **dictation (0) before meeting (1)**.
  Meetings run window by window (`asr-engine.md`); a dictation gets its turn
  between two windows. Measured: a 20 s dictation takes 0.74 s when idle and
  3.1–4.6 s during a running meeting job. Through the stream endpoint: a
  meeting step holds the one worker until the first stream block is queued,
  after which that block runs before the waiting second meeting step. The
  priority applies across the endpoint, not only at the queue.
- **Two constants for concurrency: `GPU_WORKERS` and `MEETING_JOBS_MAX`**,
  module level in `sttich/server.py`, both 1. `GPU_WORKERS` is the number of
  worker threads of the `GpuQueue`, `MEETING_JOBS_MAX` the `max_workers` of the
  job pool. Both are read at CONSTRUCTION (`GpuQueue()` and `Engine(...)`) as
  module attributes, never bound as default arguments (a default is evaluated
  at `def`, and `server.GPU_WORKERS = 2` in a test would have no effect).
  `GpuQueue()` stays callable without arguments. No start switch. With more
  than one worker the priority still applies per pickup from the queue; two
  dictations interleave block by block. Any value other than 1 is a new
  decision backed by a measurement.
- **Stream limits.** At most 30 minutes of audio per stream
  (`STREAM_MAX_AUDIO_SECONDS`), beyond that 413; if no data arrives for 30 s
  (`STREAM_IDLE_TIMEOUT_SECONDS`), 408; if the body ends with half a sample,
  400. In all three cases and on a disconnect the session is discarded and its
  not-yet-started blocks leave the GPU queue. Why 30 minutes: a protection
  limit, not a measured value. The stream is for dictation (seconds to a few
  minutes); long recordings go through `POST /v1/jobs`. The limit is the only
  cap on a stream's memory and, without auth and without a limit on concurrent
  streams, the only brake on a client that does not stop.
- **What the limits measure exactly.** The 30 s measure only the wait for the
  next body piece, not `feed()` or `finish()`: every `__anext__()` has its own
  timeout. Smoothing the read loop into a plain `async for` would lose the
  limit or move it onto compute time. The 408 also applies BEFORE the first
  piece. If `Content-Length` announces more than
  `STREAM_MAX_AUDIO_SECONDS · 16000 · 2` bytes (57.6 MB), the stream answers
  413 after the format check and before a session exists; exactly the limit is
  allowed. A chunked body has no header and only breaks the limit in the body
  (at most 57.6 MB plus one piece). Once a limit triggers, no further body
  message is read. Both numbers are module constants so a test can make them
  small.
- **A stream handler is `async def` and keeps the event loop free.**
  `request.stream()` is an async generator: it yields every non-empty body
  piece and finally exactly one `b''`, and raises `ClientDisconnect` on a
  disconnect. The handler itself must keep the loop free (the file endpoints
  are `sync def` and therefore already in the thread pool). ALL CPU work of the
  stream goes through `run_in_threadpool`: building the session (own VAD,
  12–31 ms), `feed()`, `finish()`, and the response formatting including the
  glossary replacement. `abort()` does NOT go to the thread pool: it only
  cancels futures, and an error path that first needs a thread is one too many.
- **Cancelled does not mean gone.** `abort()` is `Future.cancel()` and only hits
  what has not started: a block already RUNNING on the GPU finishes, its GPU
  time is spent and its result discarded. Cancelled entries physically STAY in
  the priority queue until the worker picks them up and skips them (`qsize()`
  only drops then); their samples hang on the entry until then, 1.8 MB float32
  per 28 s block. Only the 30-minute limit caps this: at most 57.6 MB of body
  (PCM s16le), up to 115.2 MB float32 in memory per stream.
- **No limit on concurrent streams.** `GpuQueue` serializes the GPU steps
  anyway (SA-5), a stream costs at most 115.2 MB float32, and the service is
  meant for a trusted network. Whoever opens it further needs auth and a limit.
- **A disconnect in the middle of the body answers 499.** 499 is an nginx
  convention, not an RFC. The choice rests on uvicorn 0.53.0: `send` returns
  silently after a disconnect, so the response costs nothing and replaces a
  re-raise that would appear as "Exception in ASGI application" in the log.
  Whether a client sees a 413/408/400 while it is still sending is up to HTTP.
- **`abort()` on EVERY error path, in EXACTLY ONE place.** A single
  `except BaseException` that aborts first and without distinction. `finish()`
  is NEVER called on an error path (it waits for the futures). Why: a narrower
  clause added later (say `except HTTPException`) would silently skip the abort
  and the blocks would keep running through the GPU.
- **Meeting jobs run one after another** (`MEETING_JOBS_MAX = 1`), diarization
  in parallel on the CPU.
- **Jobs and results live in memory only** and expire after 24 h or with a
  restart. Why: meeting contents do not belong on the server's disk. Uploaded
  files are deleted after processing.
- **The expiry rule has EXACTLY ONE home, a module function.**
  `server._expire(jobs)` deletes every job whose CREATION is older than
  `JOB_TTL_SECONDS` and is called from EVERY read path (`GET /v1/jobs`,
  `GET /v1/jobs/{id}`) and from `Engine.submit_job`; `JOB_TTL_SECONDS` is read
  on every call. Why module level and not a method: `engine._expire()` would be
  an EIGHTH point on the engine object, and `create_app` uses exactly seven
  (SA-4). A cleanup rule with more than one caller belongs next to the data,
  not on the object that happened to be the first caller.
- **No auth.** Meant for a trusted LAN or VPN. If the service becomes reachable
  beyond that, auth is a prerequisite, not an option, for everything. This also
  applies to the six glossary endpoints: whoever reaches the service may
  report, read and decide, i.e. write the glossary file. Roles via bearer
  tokens were considered and deferred until practice demands them.
- **The deployment does not change the interface.** `create_app` knows no
  device and no engine; both are bound at start in `Engine` (`asr-engine.md`,
  "Device and deployment"). The only difference a client can see between a
  laptop and a GPU server is `device` in `/health`. Endpoints, fields, status
  codes, limits and dictation priority are literally the same; the client only
  swaps the address. Why: one backend for both cases; an `if device == "cpu"`
  in `create_app` would be the start of two servers. Anything the CPU needs
  differently (threads, compute_type) becomes an engine start switch, never a
  branch in an endpoint.
- **The engine choice does not change the interface.** Likewise
  `--engine faster-whisper|parakeet|moonshine` is bound at start in `Engine`.
  A client can only see it in `/health`: `model` names the model of the chosen
  engine (`large-v3-turbo`, `parakeet-tdt-0.6b-v3-int8`,
  `moonshine-streaming-tiny-de`), `device` is `cpu` for Parakeet and Moonshine.
  `language` is still accepted and mirrored in `verbose_json.language` even when
  the engine ignores it. Meeting jobs work with every engine through the same
  interface in the same 120 s windows; for the CPU engines that is allowed, not
  a goal.
- **"`create_app` knows no engine" is a test, not an intention.** Checked via
  `inspect.getsource(server.create_app)`: no engine name (`parakeet`,
  `faster-whisper`), no model constant (`FW_MODEL`, `PARAKEET_MODEL`), no
  `ENGINES`, no `transcribe_fn`, no `engine.engine`. `create_app` uses exactly
  seven points of the engine: `model`, `device`, `jobs`, `gpu.pending()`,
  `dictate`, `new_stream_session`, `submit_job`. Limit: this is a text predicate
  on source code, which is usually a bad test; it fits here because the rule
  itself is about text ("this name does not appear in this function").

## Glossary

The logic (format, matching, ranking, file behaviour) is in `glossary.md`;
this is what the SERVER does with it. The query parameter works on all three
transcription endpoints and always adds to the file; no form field, no header.
Endpoints, formats, status codes and limits stay unchanged otherwise.

- **Start switch `sttich-server --glossary-file PATH`**; without it no glossary
  from a file. `main()` builds `glossary.FileGlossary(path)` and passes it to
  `create_app(engine, glossary=…)`. If the file is missing or broken the server
  starts anyway (warning, `glossary.md`). `main()` passes as keywords EXACTLY
  those of the GIVEN switches and never a written-out `None`; without any
  glossary switch `create_app(engine)` gets ONE argument.
- **`Engine` stays unchanged.** The glossary is not an eighth point of the
  engine (SA-4). It travels as a parameter of `create_app` and, for meeting
  jobs, ON THE JOB: `Job.glossary: list[Entry]` (the parameter's entries,
  default empty) and `Job.glossary_file: FileGlossary | None`. `Job.public()`
  is unchanged; the job status shows no glossary. Why on the job: `_run_job`
  only knows the job, and the file should be read at the end of the job.
- **Query parameter `glossary`** (optional, a string in the format of
  `glossary.md`, `;`-separated) on `POST /v1/audio/transcriptions`,
  `POST /v1/audio/stream` and `POST /v1/jobs`. Always as query, never as a form
  field (for the stream the body is the audio) and never as a header (Latin-1,
  umlauts). Limit: h11 accepts 16 KiB for request line and headers, an umlaut
  costs 6 bytes encoded; that suffices for about 200 entries, the big list
  belongs in the file. curl: `--url-query 'glossary=…'` (from 7.87). A missing
  or empty parameter is no error: an empty request glossary.
- **400 as the FIRST check.** A broken parameter (`GlossaryError`) gives exactly
  400 with `detail` `glossary: <message>`, BEFORE everything else in the
  handler: for dictation before saving the upload and before decoding; for the
  stream before the format check, before the `Content-Length` check and before a
  session exists (no byte is read); for jobs before the `date` check and before a
  job exists. Why first: an error the client fixes in a second should not cost
  a minute of GPU.
- **Replacement points.** Dictation and stream: in `_dictation_response` ONCE
  over the whole joined text, before it goes into `json`, `text` or
  `verbose_json`; in `verbose_json` additionally each `segments[i].text` per
  segment (`log=False`), and a name across a segment boundary stays unchanged
  there (deliberately). `_dictation_response` merges the request entries with
  `glossary.entries()` THERE, at replacement time, never earlier. Fields,
  rounding, status codes and `duration`/`processing_seconds` stay the same.
  Meeting: at the END of `Engine._run_job`, after `merge.assign_speakers`, the
  job merges `job.glossary` with `job.glossary_file.entries()`, calls
  `output.build_markdown(merged, meta, glossary=entries)` (per speaker turn)
  and replaces the text of every segment in `job.merged` (new objects,
  `log=False`), so `?format=json` reads replaced segments too.
- **`processing_seconds` does not include the replacement** at either endpoint:
  the stopwatch stops before the response formatting (the replacement costs
  milliseconds).
- **`/health` does not show the glossary.** It has exactly five fields (SA-3).
  Whether the file was read is in the log.
- **Logging.** `main()` configures logging (`logging.basicConfig`, level INFO,
  format with logger name) BEFORE `uvicorn.run`; otherwise no INFO line of
  `sttich.glossary` reaches the journal (Python only prints WARNING and above
  without configuration, and uvicorn configures only its own loggers).
- **OpenAPI.** The schema declares the error codes: the stream 400/408/413/499,
  the file endpoint 400 (including a broken `glossary`), `POST /v1/jobs` 400
  (`date` or `glossary` broken), each with one sentence.
- **Byte for byte without a glossary.** Without the parameter and without a
  file (or with an empty or missing file) every response of the three endpoints
  is byte for byte what it is without the feature.

## Glossary maintenance — candidate endpoints, no auth

The logic (line format, checks, covered/reported, decisions, archive,
concurrency) is in `candidates.md`, the text addition to the glossary file in
`glossary.md`, "Writing the file"; this is what the SERVER does with it.

- **ONE start switch, server only, never the CLI:** `--candidates-file PATH`
  (the candidate file; the archive lies next to it), default `None`. `main()`
  builds `candidates.CandidateBox(args.candidates_file,
  glossary_path=args.glossary_file or None, guard=guard.check)` exactly when the path is given and
  not empty. A missing file means an empty box; broken lines do not stop the
  start (WARNING per file). No switch for tokens or roles.
- **`create_app(engine, glossary=None, candidates=None)`**, all three
  positional-or-keyword. `main()` passes as keywords exactly those of the given
  switches; never a written-out `None`.
- **`Engine` stays unchanged, and the seven points stay seven (SA-4).** None of
  the six glossary endpoints reads an engine attribute, queues anything in the
  `GpuQueue` or touches a job.
- **The six endpoints:**

  | Endpoint | Purpose |
  |---|---|
  | `GET /v1/glossary` | the file glossary as JSON |
  | `GET /v1/glossary/candidates` | the open box |
  | `POST /v1/glossary/candidates` | report candidates |
  | `POST /v1/glossary/candidates/decide` | accept or reject |
  | `GET /v1/glossary/candidates/archive` | the decided messages |
  | `GET /v1/glossary/replacements` | heard → replaced, with counts (`candidates.md`, "Replacements") |

  None reads an `Authorization` header; sending one changes no response, and no
  endpoint ever answers 401 or 403.
- **Order of checks, the same at all six:** (1) SWITCH: `GET /v1/glossary`
  without `glossary=` answers exactly 404 (`detail` names `--glossary-file`);
  the five endpoints of the box without `candidates=` answer exactly 404
  (`detail` names `--candidates-file`), without reading, writing or creating a
  file and without reading the body. (2) BODY: only then does a POST handler
  read the body. Why switch before body: an unconfigured endpoint answers like
  an unknown path and writes nothing; a client reporting to the wrong server
  sees that immediately.
- **`GET /v1/glossary`:** 200 with the JSON list of `glossary.entries()` AT CALL
  TIME, per entry exactly `name` (str), `variants` (list of str), `literal`
  (list of bool, length `1 + len(variants)`), `line` (int); the fields of
  `Entry` without `source` (always `file`). That is the version the server
  applies NOW: after a change of the file (also through `decide`) the new one,
  for a missing or broken file the last good one; an empty version is `[]` with
  200. Why JSON and not the file text: the client should not have to parse (the
  `!` comes as `literal`), and a broken file has no valid text.
- **`GET /v1/glossary/candidates`:** 200 with
  `[dataclasses.asdict(m) for m in box.pending()]`: per message exactly the
  seven keys in `FIELDS` order, in file order; an empty box is `[]`.
- **`POST /v1/glossary/candidates`:** the handler reads the RAW body itself
  (`await request.body()`, no FastAPI body model) and passes it to
  `check_report`: a `CandidateError` is exactly 400 with `detail`
  `candidates: <message>`, with nothing written; NEVER 422, not even for a body
  that is not JSON. Valid: 200 with exactly the list from
  `box.report(host, candidates, glossary.entries() if glossary else [])`
  (`covered` with `replaced`, or `reported` with `id` and `count`). Without a
  file glossary nothing is covered. An `OSError` while writing is exactly 500
  with `detail` `candidates: <message>`; the client then knows nothing was
  stored.
- **`POST /v1/glossary/candidates/decide`:** raw body to `check_decision`,
  `CandidateError` is exactly 400; valid: `box.decide(d)`. A `Conflict`
  (accept without `--glossary-file`; glossary file broken or not UTF-8;
  collision) is exactly 409 with `detail` `candidates: <message>`, and nothing
  is written; an `OSError` of a seam is exactly 500 (then the order in
  `candidates.md` applies: a message at most twice, never gone); otherwise 200
  with exactly `{"decision", "archived", "unknown", "line", "written"}`. Why 409
  for the state: the request is well-formed (400 would be wrong), the endpoint
  exists and is configured (404 would be wrong); it is rejected because the
  STATE of the glossary does not allow the entry, which is what 409 says.
- **`GET /v1/glossary/candidates/archive`:** 200 with `box.archive()`: per
  decided message exactly the eleven keys `FIELDS + DECISION_FIELDS` in that
  order, in file order; rejected ones recognizable by `decision`; an empty
  archive is `[]`.
- **The loop stays free.** The two POST handlers are `async def` (they read the
  body themselves) and hand checking, glossary matching, deciding and file
  access as a whole to `run_in_threadpool`. The three GET handlers are
  `sync def` and therefore in the thread pool anyway. Nothing goes through the
  GPU queue.
- **OpenAPI.** The five endpoints declare their error codes (`404` plus `400`,
  `409`, `500` as applicable).
- **Byte for byte without the switch.** Without `candidates=` every response of
  the other endpoints is unchanged. `/health` shows no box; whether one is
  configured is answered by `GET /v1/glossary/candidates` (200 or 404) and the
  log.
- **No auth, deliberately.** Whoever reaches the server can report, read and
  decide, i.e. write the glossary file. A mistake or a stranger's action leaves a
  text line in a readable file, recorded in the archive (for `decide` with
  `ids`) and as an INFO line in the log, to be undone by hand; it reaches
  neither dictations, meetings nor the machine. On a laptop
  (`--host 127.0.0.1`) only the own client reaches the service anyway, and
  without `--candidates-file` the candidate endpoints are 404.
- **Log.** The logger `sttich.candidates` reaches the journal through the same
  `logging.basicConfig`; one INFO line per report request with at least one
  candidate and per decision, broken lines as WARNING per change of their count.
  A 404 writes no line.
- **Not built:** roles or tokens, editing/deleting single messages, a filter
  (`?host=`), deleting or renaming glossary lines over HTTP, a limit on
  concurrent requests, a box field in `/health`, a web UI.

## Invariants

| ID | Statement |
|---|---|
| SA-1 | For every segment list and every `response_format` in {json, text, verbose_json}, status code, media type and body of `POST /v1/audio/stream` equal those of `POST /v1/audio/transcriptions` for the same segments, except `duration` (audio length of the body) and `processing_seconds` (end of body to response). |
| SA-2 | For a body with more than `STREAM_MAX_AUDIO_SECONDS` of audio the stream answers 413 (already on an announced `Content-Length`, before a session exists), for an odd byte count 400, for an unknown `response_format` 400 before a byte is fed; in each case every not-yet-started block of the session is cancelled and no result is delivered. |
| SA-3 | For every start configuration `GET /health` answers 200 with exactly the fields `status`, `model`, `device`, `gpu_queue`, `jobs_active`, and `device` names the device the model computes on. |
| SA-4 | The source of `create_app` contains no engine name, no model constant, no `ENGINES`, no `transcribe_fn` and no `engine.engine`; `create_app` uses exactly the seven engine points `model`, `device`, `jobs`, `gpu.pending()`, `dictate`, `new_stream_session`, `submit_job`. |
| SA-5 | For any load of dictations, streams and meeting jobs in any order and overlap, at most `GPU_WORKERS` steps compute at the same time and at most `MEETING_JOBS_MAX` meeting jobs run at the same time; a waiting dictation step runs before every waiting meeting step; steps of equal priority in submission order. |
| SA-6 | `GET /v1/jobs/{id}` has exactly the fields of `Job.public` with times as ISO 8601 strings in UTC; a job created more than `JOB_TTL_SECONDS` ago is 404 on both GETs, a younger one never; `submit_job` queues every job exactly once. |
| SA-7 | The `verbose_json` response of both dictation endpoints has exactly `task`, `language`, `duration`, `text`, `segments`, `processing_seconds` with `task == "transcribe"`; every segment exactly `id`, `start`, `end`, `text` with `id` counting from 0; every time rounded to 2 decimals; `json` has exactly `text`; any other `response_format` is exactly 400. |
| SA-8 | For every engine × device × compute_type × threads, `/health` has the five SA-3 fields, `model` names the chosen engine's model, `device` is `cpu` for the CPU engines; the dictation responses do not depend on the engine (apart from SA-1's exceptions), including the mirrored `language`. |
| SA-9 | `_save_upload` writes EXACTLY the uploaded bytes into a temp file with the extension of the file name (`.bin` without one), outside the repo, and the file no longer exists after processing. |
| SA-10 | For every meeting job and EVERY outcome (success; an exception in any single step), `_run_job` sets `status=running` and `started` before the first step, `audio_seconds` once decoded, progress monotonically increasing, finally `done` OR `error` with `Type: message`; `finished` is set and the upload deleted in EVERY case. |
| SA-11 | For the three transcription endpoints a broken `glossary` parameter is exactly 400 with no engine call, no job and no temp file; text in all formats equals `replace(joined text, merge(param, file))`, each `verbose_json` segment `replace(segment text, …)`; the meeting Markdown is `build_markdown(..., glossary=merge(job.glossary, file at job end))`; without parameter and file every response is byte for byte unchanged. |
| SA-12 | `build_markdown` is called EXACTLY ONCE per meeting job with a `meta` of exactly `created`, `modified`, `meeting_date`, `audio_file`, `duration_min`, `speaker_count`, defined as in `_run_job`. |
| SA-13 | `_run_job` calls its five seams (`audio.decode`, `diarize.diarize`, `transcribe_meeting`, `merge.assign_speakers`, …) exactly once each with the documented arguments, passing on the IDENTICAL objects; a diarization exception reaches the job status. |
| SA-14 | `job.audio_seconds` is exactly `round(audio.duration_seconds(samples), 1)` of the DECODED samples. |
| SA-15 | If merged meeting segments contain a glossary hit, `job.merged` carries the replaced text as NEW objects with all other fields unchanged, and `_run_job` itself logs no replacement line (those come from the speaker turns in `build_markdown`). |
| SA-16 | A meeting job ends `done` with the entries `merge(job.glossary, [])` without a file, `merge(job.glossary, file.entries())` otherwise; the file is read exactly once, at the END of the job. |
| SA-17 | `main` passes to `create_app` as FIRST positional argument exactly the `Engine` object it built. |
| SA-19 | For every app (`create_app(engine)`, with `glossary=`, with `candidates=`, with both) the six glossary endpoints ignore any `Authorization` header and never answer 401/403; without the respective switch they answer exactly 404 without file access or body read; with it they answer as described in "Glossary maintenance". |
| SA-20 | `main()` builds a `CandidateBox` exactly when `--candidates-file` is given and non-empty, a `FileGlossary` exactly when `--glossary-file` is, passes exactly those as keywords and the built engine as first argument; `logging.basicConfig` (INFO, with `%(name)s`) runs first; there is no token or role switch (unknown switches end with exit code 2); all other switches keep their names, types, choices and defaults. |

SA-18 was rejected (covered by SA-11).
