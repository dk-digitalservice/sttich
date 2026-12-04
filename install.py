#!/usr/bin/env python3
"""One-time setup flow for sttich.

Steps:
  1. Check uv availability
  2. uv sync  -> venv (Python 3.11) + dependencies
  3.+4. Choose transcription engine(s) (Whisper/Parakeet/both) and download
        models — including core models (Silero VAD + speaker embedding)
  5. Check ffmpeg availability
  6. Create platform-specific launcher (+ PATH hint)
  7. Quick test: 5-second dummy audio through the pipeline

Usage:  python install.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IS_WINDOWS = os.name == "nt"


def _venv_sttich() -> Path:
    if IS_WINDOWS:
        return ROOT / ".venv" / "Scripts" / "sttich.exe"
    return ROOT / ".venv" / "bin" / "sttich"


def step_uv() -> bool:
    print("[1/7] Checking uv ...")
    if shutil.which("uv") is None:
        print(
            "  ✗ uv not found. Please install:\n"
            "    https://docs.astral.sh/uv/getting-started/installation/"
        )
        return False
    print("  ✓ uv found")
    return True


def step_sync() -> bool:
    print("[2/7] uv sync (venv + dependencies, Python 3.11) ...")
    proc = subprocess.run(["uv", "sync"], cwd=ROOT)
    if proc.returncode != 0:
        print("  ✗ uv sync failed")
        return False
    print("  ✓ Environment ready")
    return True


def step_models() -> list[str] | None:
    print("[3/7 + 4/7] Selecting models + downloading ...")
    # Lazy import: works when run from the repo root.
    try:
        from sttich import models
    except ImportError:
        sys.path.insert(0, str(ROOT))
        from sttich import models  # type: ignore

    print("  Which transcription engine(s) to install?")
    print("    [1] Whisper large-v3-turbo  — best quality, ~1.0 GB   (default)")
    print("    [2] Parakeet TDT v3         — faster (~8x realtime), ~0.65 GB")
    print("    [3] both")
    choice = _ask("  Choice [1/2/3, Enter=1]: ", default="1")
    selection = {
        "1": ["whisper"],
        "2": ["parakeet"],
        "3": ["whisper", "parakeet"],
    }.get(choice)
    if selection is None:
        print(f"  Invalid input '{choice}' — using default (Whisper).")
        selection = ["whisper"]

    print(f"  Downloading core models (VAD + embedding) + {', '.join(selection)} ...")
    try:
        models.download(selection)
    except Exception as exc:  # noqa: BLE001 - setup should show a clear message
        print(f"  ✗ Model download failed: {exc}")
        return None
    print("  ✓ Models in cache")
    return selection


def step_ffmpeg() -> bool:
    print("[5/7] Checking ffmpeg ...")
    if shutil.which("ffmpeg") is None:
        print(
            "  ⚠ ffmpeg not found. sttich needs ffmpeg for audio conversion:\n"
            "    Windows (winget): winget install ffmpeg\n"
            "    Linux   (apt):    sudo apt install ffmpeg\n"
            "    macOS   (brew):   brew install ffmpeg"
        )
        return False
    print("  ✓ ffmpeg found")
    return True


def step_launcher() -> None:
    print("[6/7] Creating launcher ...")
    target = _venv_sttich()

    if IS_WINDOWS:
        launcher = ROOT / "sttich.bat"
        launcher.write_text(
            f'@echo off\r\n"{target}" %*\r\n', encoding="utf-8"
        )
        print(f"  ✓ {launcher}")
        print(f"    Tip: add directory {ROOT} to PATH, "
              "to call 'sttich' from anywhere.")
        return

    # Linux / macOS
    bin_dir = Path.home() / ".local" / "bin"
    answer = _ask(f"  Create launcher at {bin_dir}/sttich? [Y/n] ", default="y")
    if answer.lower().startswith("n"):
        print(f"    Skipped. Directly callable via: {target}")
        return

    bin_dir.mkdir(parents=True, exist_ok=True)
    launcher = bin_dir / "sttich"
    launcher.write_text(f'#!/bin/sh\nexec "{target}" "$@"\n', encoding="utf-8")
    launcher.chmod(0o755)
    print(f"  ✓ {launcher}")

    path_env = os.environ.get("PATH", "")
    if str(bin_dir) not in path_env.split(os.pathsep):
        print(f"    Note: {bin_dir} is not in PATH. Add e.g.:")
        print(f'      export PATH="$HOME/.local/bin:$PATH"')


def step_selftest(engine: str) -> None:
    print(f"[7/7] Quick test with 5-second dummy audio (engine: {engine}) ...")
    if shutil.which("ffmpeg") is None:
        print("  ⚠ Skipped (ffmpeg missing).")
        return

    sttich_bin = _venv_sttich()
    if not sttich_bin.exists():
        print(f"  ⚠ Skipped ({sttich_bin} not found).")
        return

    with tempfile.TemporaryDirectory() as td:
        dummy = Path(td) / "selftest.wav"
        gen = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "sine=frequency=220:duration=5",
                "-ar", "16000", "-ac", "1", str(dummy),
            ]
        )
        if gen.returncode != 0:
            print("  ⚠ Could not create dummy audio.")
            return

        run = subprocess.run([str(sttich_bin), str(dummy), "--engine", engine, "--output", td])
        if run.returncode == 0:
            print("  ✓ Pipeline ran successfully")
        else:
            print("  ⚠ Quick test finished with error (exit "
                  f"{run.returncode}). Check the output above.")


def _ask(prompt: str, default: str) -> str:
    try:
        ans = input(prompt).strip()
    except EOFError:
        return default
    return ans or default


def main() -> int:
    print("=== sttich Setup ===\n")
    if not step_uv():
        return 1
    if not step_sync():
        return 1
    engines = step_models()
    if engines is None:
        return 1
    step_ffmpeg()      # warning, but no abort
    step_launcher()
    step_selftest(engines[0])
    print("\n=== Setup complete ===")
    print("Usage:  sttich recording.mp3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
