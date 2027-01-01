# sttich 🦜

Local speech-to-text that stays on your own hardware: meeting transcription with
speaker diarization, and a dictation server you can talk to from any app. No
cloud, no API key, no audio leaving your network.

The name is STT plus *Sittich*, German for parakeet, one of the engines.

## What it does

- **Meeting transcription:** an audio file in, a Markdown document out, with
  speaker labels and timestamps (`sttich meeting.m4a`). Speaker count is
  estimated automatically.
- **Dictation server:** `sttich-server` keeps one model loaded and serves an
  OpenAI-compatible `/v1/audio/transcriptions` endpoint, meeting jobs over
  HTTP, and a dictation stream that is transcribed while you are still
  speaking, so the text is ready about a second after you stop (see
  [Fast without live streaming](#fast-without-live-streaming)).
- **Dictation client for Wayland/sway:** press a key, speak, press again; the
  text lands in the window you started in. Falls back from a GPU server on your
  LAN to a local CPU server automatically.
- **Proper-name glossary:** corrects names the model keeps mishearing
  (`Pferdium` → `Ferdium`). Clients, e.g. an AI coding assistant reading your
  dictated prompts, can report misheard names to a central inbox; you review
  them later in one go.

Built for German first (the default language), but the engines are
multilingual.

## Fast without live streaming

Dictation in sttich has no live preview, and it does not need one to feel
instant. The client sends the audio to the server while you speak. The server
cuts it at speech pauses into blocks of at most 28 s and transcribes each block
as soon as it is complete. When you stop, only the last block is left, so the
text arrives about a second later.

Why not real streaming with text appearing as you talk? A running preview is
distracting while you think aloud, and streaming models are weaker than
models that see a whole sentence. Cutting at pauses lets sttich run a full
model (Whisper large-v3-turbo with beam search on a GPU) and still be fast.
Details: [docs/architecture/chunking.md](docs/architecture/chunking.md).

## Engines

| Engine | Runs on | Typical use | Numbers (German, 5-minute meeting recording) |
|---|---|---|---|
| `faster-whisper` (large-v3-turbo, int8, beam 5) | NVIDIA GPU or CPU | GPU server: dictation and meetings | 19.9 % WER in 7.6 s on a GTX 1080 |
| `parakeet` (Parakeet TDT 0.6B v3, int8) | CPU | dictation on a laptop | RTF ~0.2 on a laptop CPU, ~1.4 GB RAM |
| `moonshine` (Moonshine Streaming Tiny, German) | CPU | machines with little RAM | RTF ~0.04, ~250 MB RAM |

The CLI additionally offers sherpa-onnx Whisper and Parakeet. Details and all
measurements: [docs/architecture/asr-engine.md](docs/architecture/asr-engine.md).

## Quick start

Requirements: Linux (the CLI also runs on Windows), [uv](https://docs.astral.sh/uv/),
ffmpeg. Models are downloaded on first use to `~/.cache/sttich/models`.

**Meeting transcription (CLI):**

```bash
git clone https://github.com/dk-digitalservice/sttich.git
cd sttich
python install.py              # choose engines, download models, create a launcher
sttich meeting.m4a --output ~/meetings/
```

**Dictation server on a GPU machine:**

```bash
uv sync --extra faster-whisper --extra gpu --extra server
uv run sttich-server --port 9001
curl -F file=@dictation.wav http://localhost:9001/v1/audio/transcriptions
```

(CTranslate2 needs the cuBLAS/cuDNN libraries from the `gpu` extra on
`LD_LIBRARY_PATH`; see [INSTALL.md](INSTALL.md).)

**Dictation server on a laptop (CPU):**

```bash
uv sync --extra server
uv run sttich-server --engine parakeet --device cpu --host 127.0.0.1 --port 9001
```

**NixOS:** the repo is a flake with a NixOS module, a home-manager module and
packages:

```nix
services.sttich-server = { enable = true; openFirewall = true; };   # NixOS
programs.sttich-dictate.enable = true;                              # home-manager
```

For a complete, step-by-step setup (also suitable for an AI agent to follow),
see **[INSTALL.md](INSTALL.md)**.

> **There is no authentication.** Run the server on a trusted LAN or VPN, or
> bind it to `127.0.0.1`. Whoever reaches the port can transcribe and edit the
> glossary.

## The CLI

```bash
sttich recording.mp3                                   # Markdown next to the file
sttich recording.mp3 --output ~/meetings/ --prefix-date --prefix team-
sttich recording.mp3 --date 2026-06-10 --speakers 4 --engine faster-whisper
```

| Option | Meaning |
|---|---|
| `--output` | target folder or file path |
| `--prefix`, `--suffix`, `--prefix-date` | file name parts |
| `--date` | meeting date (default: from the file name or today) |
| `--speakers` | expected number of speakers (default: estimated) |
| `--engine` | `whisper` (default), `parakeet`, `faster-whisper` |
| `--compute-type` | precision for faster-whisper (default `int8`) |
| `--threads`, `--parallel` | CPU threads; run transcription and diarization in parallel |
| `--glossary-file`, `--glossary` | proper-name glossary (see below) |

Output:

```markdown
---
created: 2026-06-02T10:00:00
modified: 2026-06-02
tags: [meeting, transcript]
meeting_date: 2026-06-02
audio_file: kickoff.mp3
duration_min: 47
speaker_count: 3
participants: []
topic: ""
---

**[Sprecher-1 | 00:00:12]** Ich würde vorschlagen, dass wir mit dem RAG-Thema anfangen.
**[Sprecher-2 | 00:00:45]** Gute Idee.
```

## The server

| Endpoint | Purpose |
|---|---|
| `POST /v1/audio/transcriptions` | dictation, OpenAI-compatible (`file`, `language`, `response_format` = `json`/`text`/`verbose_json`) |
| `POST /v1/audio/stream` | dictation as a stream: raw PCM s16le, 16 kHz, mono, chunked; answers once when the body ends |
| `POST /v1/jobs` | meeting job (`file`, optional `speakers`, `date`, `prefix`, `language`) |
| `GET /v1/jobs/{id}`, `GET /v1/jobs/{id}/result` | status; Markdown (or `?format=json`) |
| `GET /v1/glossary`, `/v1/glossary/candidates…` | glossary and candidate inbox (optional) |
| `GET /health`, `/docs` | status, Swagger UI |

Streaming a dictation while recording:

```bash
pw-record --raw --rate 16000 --channels 1 --format s16 - \
  | curl -X POST -T - 'http://localhost:9001/v1/audio/stream?language=de'
```

The wait after you stop is at most one block (about 2 s on a laptop CPU, well
under 1 s on a GPU; see [Fast without live streaming](#fast-without-live-streaming)).
Dictation always goes before meeting work in the queue.

Start options: `--engine`, `--device auto|cuda|cpu`, `--compute-type`,
`--threads`, `--host`, `--port`, `--glossary-file`, `--candidates-file`.
Everything about endpoints, limits and behaviour:
[docs/architecture/server-api.md](docs/architecture/server-api.md).

## Dictation client (Wayland/sway)

`clients/wayland/` contains the client: `sttich-toggle.sh` starts and stops a
recording (bind it to a key), `sttich-dictate.sh` streams the audio to the first
server that answers and pastes the result, `sttich-waybar.sh` shows the status.
Example sway bindings and a waybar module are in `clients/wayland/examples/`.
Every recording is kept locally until it was transcribed, so a dead server
loses nothing (`sttich-dictate.sh retry`).
While you speak, music is paused: the client fades the output out, pauses
every MPRIS player that is playing (Spotify, YouTube in the browser, …) and
resumes exactly those afterwards with a fade-in. `STTICH_DICTATE_MEDIA=duck`
turns the output down instead (to `STTICH_DICTATE_DUCK`, default 0.2), `off`
leaves sound alone.

## Glossary

A glossary file holds one entry per line, the correct spelling first:

```
Ferdium = Pferdium, Ferdiom
!homeserver = Homeserfer, !Home-Server
```

Matching is fuzzy (Levenshtein) on a normalized form; a `!` marks a spelling
that must match literally. Start the server with `--glossary-file`; per request
the query parameter `glossary` adds entries. With `--candidates-file` the
server also collects reported misheard names and records what it replaced;
`tools/glossary/` has the two command-line tools to report and review them. An
accepted spelling that would replace another known name or a common German word
is refused unless marked with `!`. Details:
[docs/architecture/glossary.md](docs/architecture/glossary.md),
[docs/architecture/candidates.md](docs/architecture/candidates.md),
[tools/glossary/README.md](tools/glossary/README.md).

## Documentation

- [INSTALL.md](INSTALL.md): installation step by step
- [docs/architecture/](docs/architecture/): how it works and why, with the
  measurements behind each decision
- [docs/lessons/](docs/lessons/): traps we ran into

## Development

```bash
uv sync --extra server --extra faster-whisper
uv run pytest -q
```

Tests need no GPU and no model. On a shared machine use
`bash scripts/test-run.sh pytest -q` (memory and CPU capped). With Nix:
`nix develop`. Testing strategy: [docs/architecture/testing.md](docs/architecture/testing.md).

## License

MIT, © 2026 DK Digitalservice. See [LICENSE](LICENSE). Exception: the word list
`sttich/words_de.txt` comes from
[FrequencyWords](https://github.com/hermitdave/FrequencyWords) (OpenSubtitles) and
is CC BY-SA 4.0.

Built on [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx),
[faster-whisper](https://github.com/SYSTRAN/faster-whisper),
[Moonshine](https://github.com/moonshine-ai/moonshine),
[FastAPI](https://fastapi.tiangolo.com/) and
[scikit-learn](https://scikit-learn.org/). Model licenses are those of their
publishers.
