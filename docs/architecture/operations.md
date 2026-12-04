# Operations

Where and how `sttich-server` runs: the two typical setups, the glossary and
candidate files, rollout, and what a stream costs. Everything here is the same
code with the same interface (`server-api.md`); only the start line differs.

## Two setups

| | GPU server | Local CPU machine (laptop) |
|---|---|---|
| Engine | `faster-whisper` (default) | `parakeet`, or `moonshine` with little RAM |
| Extras for `uv sync` | `faster-whisper`, `gpu`, `server` | `server` (plus `moonshine` for that engine) |
| Listens on | LAN / VPN, port 9001 | `127.0.0.1`, port 9001 |
| Serves | dictation and meeting jobs for several machines | dictation for its own user |
| Memory | ~1.6 GB model on the GPU | ~1.4 GB (Parakeet) or ~250 MB (Moonshine) plus streams |

The dictation client only swaps the server address between the two setups.

## GPU server

- **Native, no container:** a uv venv from `uv.lock` plus a systemd unit. Why:
  the CUDA builds of most distributions (nixpkgs included) start at sm_75; for
  Pascal cards (GTX 10xx) the pinned cu126 wheels are the simplest way, and one
  dependency world (`uv.lock`) is easier than two.
- Suggested layout: a system user `sttich`, state in `/var/lib/sttich` (venv,
  uv-managed Python, models), code in a separate directory that a deploy
  replaces. Before the first start:
  `uv sync --frozen --no-install-project --extra faster-whisper --extra gpu --extra server`.
- Start: `python -m sttich.server --port 9001 --threads 8`.
- Environment of the unit:
  - `LD_LIBRARY_PATH` with `site-packages/nvidia/cublas/lib`,
    `site-packages/nvidia/cudnn/lib` and the directory of `libcuda`
    (`asr-engine.md`, "Dependencies"); the code does not set it.
  - On NixOS: `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` (uv's Python
    does not know the NixOS CA path; without it the first model download
    fails), and nix-ld (or `LD_LIBRARY_PATH`) for libstdc++ and zlib of the
    manylinux wheels.
  - `ffmpeg` in `PATH` (only the file endpoints need it, the stream does not).
- Open port 9001 only to the LAN or VPN. **There is no authentication**
  (`server-api.md`, "No auth"): whoever reaches the port can transcribe, report
  glossary candidates and, via `decide`, write the glossary file.

## Local setup

For a machine without a GPU, where the server only serves its own user.

- Start: `python -m sttich.server --engine parakeet --device cpu --host 127.0.0.1 --port 9001 --threads 4`;
  before that `uv sync --frozen --no-install-project --extra server`. No `gpu`
  extra and no `LD_LIBRARY_PATH` for cuBLAS/cuDNN: the start needs nothing from
  the `gpu` extra.
- `--engine parakeet` explicitly, because the default is faster-whisper.
  `--device cpu` explicitly, so the line says what applies. `--threads`: the
  number of physical cores is a good start; 4 was measured on an i5-1245U.
- **`--host 127.0.0.1`**: no auth, so on a laptop nobody but the own client
  should reach the service. Same port as on the GPU server, so the client only
  changes the host.
- State lives in the user's home; a systemd user service is enough. It needs:
  Python 3.11 via uv; libstdc++ and zlib for the manylinux wheels; ffmpeg in
  `PATH` for the file endpoints; `SSL_CERT_FILE` for the first download on
  NixOS; write access to `~/.cache/sttich/models/`.
- First start downloads about 640 MB (`sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8`
  as tar.bz2 from the sherpa-onnx releases on GitHub) plus about 40 MB VAD and
  speaker embedding, also from GitHub; no HuggingFace. faster-whisper adds
  1.6 GB from HuggingFace only if it is used on the same machine. Afterwards
  the server runs offline.
- `/health` answers `"model": "parakeet-tdt-0.6b-v3-int8", "device": "cpu"`.
- **What a CPU machine achieves is a measurement, not a promise.** What matters
  is the real-time factor per block: above 1 the queue cannot keep up during the
  recording, and the wait after stop grows with the length of the dictation.
  The answer then is another engine or decoding (`asr-engine.md`), never a
  device branch in the code. That is exactly how Parakeet came in: turbo ran at
  RTF 1.0–1.5 on a laptop CPU.
- Meeting jobs work locally through the same interface, but transcription and
  diarization share the cores, and a dictation only gets its turn between two
  120 s windows, which take longer on a CPU. No speed is promised for this.

### Moonshine for machines with little RAM

`python -m sttich.server --engine moonshine --device cpu --host 127.0.0.1 --port 9001 --threads 4`,
after `uv sync --frozen --no-install-project --extra server --extra moonshine`.
The model (~32 MB of `.ort` files from download.moonshine.ai) is fetched at
first start. Memory about 250 MB instead of 1.1–1.4 GB with Parakeet
(`asr-engine.md`, "Third engine").

## Glossary file

- Start with a glossary: `python -m sttich.server --port 9001 --threads 8 --glossary-file /var/lib/sttich/glossary.txt`.
  Without the switch there is no file glossary (responses byte for byte as
  without the feature); the query parameter `glossary` works in any case
  (`server-api.md`, "Glossary"). Format and behaviour of the file:
  `glossary.md`. An example is `glossary.example.txt` in the repo root.
- **Maintenance while running:** the file is read on the next replacement and
  re-read only when its timestamp changes. Editing is enough, no restart. If it
  is missing or broken the service starts anyway; a file that breaks later
  leaves the last good version in place. Both show up as WARNING in the log,
  every replacement as an INFO line `<found> → <name> (exact|fuzzy, d=<n>)`
  (logger `sttich.glossary`).

## Candidate box: glossary maintenance through the server

With a candidate box the server collects misheard names reported by clients
and writes accepted entries into the glossary file itself (`candidates.md`,
`server-api.md`, "Glossary maintenance"). Use ONE central box per setup, on the
server that all clients report to; other servers start without
`--candidates-file`, and their candidate endpoints answer 404.

- Start: `python -m sttich.server --port 9001 --threads 8 --glossary-file /var/lib/sttich/glossary/glossary.txt --candidates-file /var/lib/sttich/candidates/candidates.jsonl`.
  The archive lies next to the box as `candidates.archive.jsonl`.
- **Write access to the DIRECTORIES, not just the files.** On a decision the
  server replaces the candidate file AND the glossary file via a temp file in
  the same directory and `os.replace` (`candidates.md`, "Atomicity"). The
  service user therefore needs write access to both directories. Without it
  every `accept` answers 500 (`OSError`) and the log shows why. With systemd,
  `StateDirectory=sttich` plus two subdirectories owned by the service user is
  the simplest way; avoid placing them under a directory owned by another user
  (systemd-tmpfiles refuses such paths as "unsafe path transition").
- After the first accept the glossary file belongs to the service user; the
  permission bits of the old file are kept (`0644` for a new one), so other
  users can still read it, e.g. to keep a backup copy in version control.
- **Never edit the glossary file or the box in an editor while the service
  runs:** an accept replaces the file atomically, and the editor loses. Regroup,
  delete or rename lines (there is no endpoint for that) with the service
  stopped.
- Broken lines (a half last line after a crash) appear as WARNING (logger
  `sttich.candidates`), stay in the file and are skipped.
- The box and the glossary file are the only durable state of the service
  (jobs live in memory only). Include them in your backup.

Trying it on a test port:

```sh
python -m sttich.server --device cpu --host 127.0.0.1 --port 8932 --threads 4 \
  --glossary-file /tmp/g/glossary.txt --candidates-file /tmp/g/candidates.jsonl
curl -s -X POST http://127.0.0.1:8932/v1/glossary/candidates -d '{"host": "test", "candidates": [{"heard": "Pferdium", "guess": "Ferdium", "sentence": "ich starte Pferdium", "context": "setting up a chat app"}]}'
```

With `Ferdium = Pferdium` in the glossary file the answer is `covered`; without
it `reported` with `count` 1, and 2 the second time. A `decide` with
`{"ids": ["<id>"], "decision": "accept", "entry": "Ferdium = Pferdium"}`
appends the line to the glossary file and moves the report to the archive.

## Rollout

- Deploy a commit, never a dirty working tree (e.g. `git archive HEAD` into the
  code directory, then restart the unit and wait for `/health`).
- The first start after a dependency change downloads wheels; a new model
  another ~1.6 GB.

## What a stream costs

- **There is NO limit on the number of concurrent streams.** Deliberately: the
  service is meant for a trusted network (no auth). Whoever opens it further
  needs both, auth and a limit.
- **Cost per stream:** one thread from anyio's default limiter (40) for the
  duration of `feed`/`finish`, shared with the `sync` endpoints; an own sherpa
  VAD in memory (12–31 ms to build); at most 57.6 MB of audio (30 min PCM
  s16le) plus the samples of cancelled queue entries not yet picked up, 1.8 MB
  float32 per 28 s block (`server-api.md`, "Cancelled does not mean gone").
- **Baseline** (real uvicorn, `create_app` with a fake instead of a model):
  3 s of audio at 100 ms pacing take 2.91 s wall time, end of body to response
  6.8 ms.
- **The measured stream behaviour rests on these installed versions**, not on
  documentation: uvicorn 0.53.0, fastapi 0.141.1, anyio 4.15.1, starlette and
  httpx from `uv.lock`, sherpa-onnx 1.13.2, numpy 2.4.6, ffmpeg 9.0.1; on the
  client side requests 2.34.2 and curl 8.22.0. The rules in `server-api.md`
  about `request.stream()`, the silent `send` after a disconnect and chunked
  sending were checked against exactly these versions. Upgrading them is a
  measurement, not a routine update.

## Measuring

- Measure and experiment on a separate port (8932 in this repo's tools), never
  on the port of the production service.
- On a shared machine run measurements through `scripts/test-run.sh` (CPU quota,
  `nice 15`; `STTICH_TEST_CPU` sets the quota). The cap is part of the
  measurement condition (`testing.md`).
- `scripts/fw_eval.py --engine parakeet` downloads models like the service does,
  into the same `~/.cache/sttich/models/`. On a machine where the server
  has run before this costs nothing.
