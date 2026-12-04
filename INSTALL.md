# Installing sttich

Step-by-step instructions, written so that a person or an AI agent can follow
them literally. Every step has a command and a check. If a check fails, stop
and fix that step before going on; the "If it fails" notes cover the common
causes.

Background for each decision is in [docs/architecture/operations.md](docs/architecture/operations.md).

## 0. Decide what to install

| You want | Machine | Go to |
|---|---|---|
| Transcribe meeting recordings from the command line | any Linux or Windows machine | [A. CLI](#a-cli) |
| A dictation/meeting server for several machines | Linux with an NVIDIA GPU (Pascal or newer) | [B. GPU server](#b-gpu-server) |
| Dictation on a laptop without a GPU | Linux laptop | [C. Local CPU server](#c-local-cpu-server) |
| Push-to-talk dictation into any window | sway (Wayland) | [D. Dictation client](#d-dictation-client-wayland-sway), after B or C |
| Correct misheard proper names | any server from B or C | [E. Glossary and candidate box](#e-glossary-and-candidate-box) |
| Any of the above on NixOS | NixOS | [N. NixOS](#n-nixos) instead of B–D |

A common setup is B on one machine in the LAN plus C and D on each laptop: the
client uses the GPU server when it answers and falls back to the local one.

**Security:** sttich has no authentication. Only expose the port on a trusted
LAN or VPN, or bind it to `127.0.0.1`.

## Prerequisites (all paths except N)

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
   ffmpeg (`sudo apt install ffmpeg`, `sudo dnf install ffmpeg`, `winget
   install ffmpeg`).

   Check: `uv --version` and `ffmpeg -version` both print a version.

2. Clone the repository:

   ```bash
   git clone https://github.com/dk-digitalservice/sttich.git
   cd sttich
   ```

   Check: `ls pyproject.toml uv.lock` lists both files.

uv installs Python 3.11 itself. Models are downloaded on first use to
`~/.cache/sttich/models` (for a system service: the service user's home).

## A. CLI

1. Install the environment and the models. Interactive:

   ```bash
   python install.py
   ```

   Non-interactive (for agents), with the default engine `whisper`:

   ```bash
   uv sync
   uv run python -c 'from sttich import models; models.download(["whisper"])'
   ```

   Use `["parakeet"]` for the faster, smaller engine, or both.

   Check: `uv run sttich --version` prints `sttich 0.1.0`.

2. Transcribe a file:

   ```bash
   uv run sttich recording.m4a --output ./out/
   ```

   Check: `./out/` contains a `.md` file with YAML front matter and lines like
   `**[Sprecher-1 | 00:00:12]** …`.

   If it fails with "Models missing": step 1 did not download the engine you
   chose with `--engine`.

## B. GPU server

For an NVIDIA GPU with the proprietary driver installed (`nvidia-smi` works).
The pinned CUDA wheels still support Pascal (GTX 10xx).

1. Install the environment:

   ```bash
   uv sync --frozen --no-dev --extra faster-whisper --extra gpu --extra server
   ```

   Check: `ls .venv/lib/python3.11/site-packages/nvidia/cublas/lib` lists
   `libcublas.so.12`.

2. Start the server once in the foreground:

   ```bash
   SITE=$PWD/.venv/lib/python3.11/site-packages
   export LD_LIBRARY_PATH=$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib
   uv run sttich-server --port 9001 --threads 8
   ```

   The first start downloads about 1.6 GB (the model from HuggingFace plus VAD
   and speaker embedding from GitHub). Wait for `Uvicorn running on
   http://0.0.0.0:9001`.

   Check, from a second shell: `curl -s http://localhost:9001/health` answers
   with `"model":"large-v3-turbo","device":"cuda"`.

   If `device` is `cpu`: CTranslate2 did not find `libcuda` or the cuBLAS/cuDNN
   libraries; check `LD_LIBRARY_PATH` and that the driver's `libcuda.so` is in a
   standard library path.

3. Transcribe something:

   ```bash
   curl -s -F file=@recording.wav http://localhost:9001/v1/audio/transcriptions
   ```

   Check: the answer is `{"text":"…"}` with the spoken text.

4. Run it as a service. Create a user `sttich`, put the repository somewhere it
   can read (e.g. `/opt/sttich`), run step 1 there as that user, then
   `/etc/systemd/system/sttich-server.service`:

   ```ini
   [Unit]
   Description=sttich speech-to-text server
   After=network-online.target
   Wants=network-online.target

   [Service]
   User=sttich
   WorkingDirectory=/opt/sttich
   Environment=LD_LIBRARY_PATH=/opt/sttich/.venv/lib/python3.11/site-packages/nvidia/cublas/lib:/opt/sttich/.venv/lib/python3.11/site-packages/nvidia/cudnn/lib
   ExecStart=/opt/sttich/.venv/bin/python -m sttich.server --port 9001 --threads 8
   Restart=on-failure
   TimeoutStartSec=20min

   [Install]
   WantedBy=multi-user.target
   ```

   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now sttich-server
   ```

   Check: `systemctl is-active sttich-server` prints `active`, and `/health`
   answers as in step 2.

5. Open port 9001 only towards your LAN or VPN (firewall).

## C. Local CPU server

For a laptop that serves dictation only to itself.

1. Install the environment:

   ```bash
   uv sync --frozen --no-dev --extra server
   ```

   With little RAM (8 GB) use Moonshine instead of Parakeet and add
   `--extra moonshine`.

2. Start the server once:

   ```bash
   uv run sttich-server --engine parakeet --device cpu --host 127.0.0.1 --port 9001 --threads 4
   ```

   (`--engine moonshine` for Moonshine.) The first start downloads about 680 MB
   (Moonshine: about 70 MB) from GitHub. `--threads`: the number of physical
   cores is a good start.

   Check: `curl -s http://127.0.0.1:9001/health` answers with
   `"model":"parakeet-tdt-0.6b-v3-int8","device":"cpu"`.

3. Run it as a systemd **user** service that the dictation client starts on
   demand (not at login). `~/.config/systemd/user/sttich-server.service`:

   ```ini
   [Unit]
   Description=sttich-server, local (CPU), on demand

   [Service]
   WorkingDirectory=%h/sttich
   ExecStart=%h/sttich/.venv/bin/python -m sttich.server --engine parakeet --device cpu --host 127.0.0.1 --port 9001 --threads 4
   MemoryMax=4G
   ```

   Adjust `%h/sttich` to where you cloned the repository. Then:

   ```bash
   systemctl --user daemon-reload
   systemctl --user start sttich-server
   ```

   Check: `/health` answers as in step 2. Stop it again with
   `systemctl --user stop sttich-server`; the client starts it when needed.

## D. Dictation client (Wayland, sway)

Needs: `pw-record` (PipeWire), `curl`, `jq`, `wtype`, `wl-copy`
(wl-clipboard), `notify-send` (libnotify), `swaymsg`.

1. Check the tools:

   ```bash
   for c in pw-record curl jq wtype wl-copy notify-send swaymsg; do command -v $c >/dev/null || echo "missing: $c"; done
   ```

   Check: no output.

2. Tell the client where the servers are, in order of preference, e.g. in
   `~/.config/environment.d/sttich.conf` (or your shell profile):

   ```
   STTICH_DICTATE_URLS="http://gpu-server:9001 http://127.0.0.1:9001"
   STTICH_DICTATE_LANGUAGE=de
   ```

   Without it the client uses only `http://127.0.0.1:9001`. A local address
   starts the user service `sttich-server` from C on demand and stops it again
   after 10 minutes idle.

3. Bind the keys: copy `clients/wayland/examples/sway.conf` into your sway
   config and adjust the path in `set $sttich …`. Reload sway.

4. Test: focus a text editor, press `$mod+Alt+r`, say a sentence, press
   `$mod+Alt+Shift+r`.

   Check: the sentence appears in the editor. If not:
   `journalctl --user -t sttich-dictate -n 30` shows what happened; the
   recording is kept and `clients/wayland/sttich-dictate.sh retry` sends it
   again.

5. Optional: the waybar module in `clients/wayland/examples/` shows the
   recording state.

If your microphone is quiet, set a gain, e.g. `echo 2 > ~/.config/sttich-dictate/gain`.

## E. Glossary and candidate box

1. Create a glossary file, one entry per line, correct spelling first (see
   `glossary.example.txt`):

   ```
   Ferdium = Pferdium
   ```

2. Start the server with `--glossary-file /path/to/glossary.txt`. For the
   candidate box (clients report misheard names, you accept or reject them
   later) also add `--candidates-file /path/to/candidates/candidates.jsonl`.
   The service user needs write access to both DIRECTORIES: accepting replaces
   the files atomically.

   Check: `curl -s http://localhost:9001/v1/glossary` lists the entry;
   `curl -s http://localhost:9001/v1/glossary/candidates` answers `[]`.

3. Install the tools on the machines that report or review: see
   [tools/glossary/README.md](tools/glossary/README.md).

   Check: `STTICH_SERVER=http://localhost:9001 glossary-report "Pferdium||test|test"`
   prints `covered: Pferdium → Ferdium`.

## N. NixOS

The repository is a flake. Add it as an input:

```nix
inputs.sttich = {
  url = "github:dk-digitalservice/sttich";
  inputs.nixpkgs.follows = "nixpkgs";
};
```

**GPU server** (NixOS module):

```nix
imports = [ inputs.sttich.nixosModules.default ];
hardware.nvidia = { /* your driver configuration */ };
services.sttich-server = {
  enable = true;              # faster-whisper, CUDA
  threads = 8;
  openFirewall = true;        # trusted networks only
  glossary.enable = true;     # /var/lib/sttich/glossary/glossary.txt
  candidates.enable = true;   # /var/lib/sttich/candidates/candidates.jsonl
};
```

For a CPU-only server set `engine = "parakeet";` (or `"moonshine"`).

Check after the rebuild: `systemctl status sttich-server` is active (the first
start downloads wheels and models, up to several minutes), and
`curl -s http://localhost:9001/health` answers.

**Laptop** (home-manager module): local CPU server on demand plus the
dictation client:

```nix
imports = [ inputs.sttich.homeManagerModules.default ];
services.sttich-server.enable = true;        # engine = "moonshine" for little RAM
programs.sttich-dictate = {
  enable = true;
  urls = [ "http://gpu-server:9001" "http://127.0.0.1:9001" ];
  glossaryTools = true;                      # glossary-report, glossary-review
};
```

The client commands are then on `PATH` as `sttich-toggle`, `sttich-dictate`,
`sttich-paste` and `sttich-waybar`, with `urls`, `language` and `settings`
baked in. Bind `sttich-toggle` in your sway config (see
`clients/wayland/examples/sway.conf`), best with the full path
`${config.programs.sttich-dictate.finalPackage}/bin/sttich-toggle`.

Check: `systemctl --user cat sttich-server` shows the unit; a test dictation as
in D.4 works.

**Packages without the modules:** `nix run github:dk-digitalservice/sttich -- --engine parakeet --device cpu`
starts a server; `.#sttich-dictate` and `.#glossary-tools` are the client and
the glossary tools; `nix develop` gives a shell for development.

How it works: Nix provides the pinned source, Python 3.11, ffmpeg and the
runtime libraries; the Python environment is created from `uv.lock` on first
start in the state directory (`/var/lib/sttich` or
`~/.local/state/sttich-server`). Later starts are offline.

## Updating

- Without Nix: `git pull`, repeat the `uv sync` line of your path, restart the
  service.
- With Nix: `nix flake update sttich`, rebuild. The service restarts and syncs
  its environment if `uv.lock` changed.
