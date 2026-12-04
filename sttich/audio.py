"""Audio decoding: ffmpeg pipe to in-memory float32 NumPy array.

sherpa-onnx/Parakeet does not expect a specific file format, but a
16 kHz mono float32 array. The sherpa-onnx Python API takes a NumPy
array, not a file. Therefore ffmpeg decodes the audio stream directly
as raw PCM (``-f f32le``) into a pipe, which is read into a NumPy
array without a temp file. ffmpeg is a pure in-memory decoder here,
not a file converter.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1


class AudioError(RuntimeError):
    """Audio decoding error."""


def ensure_ffmpeg() -> str:
    """Ensures ffmpeg is in PATH. Returns the path."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioError(
            "ffmpeg not found. Please install:\n"
            "  Windows (winget): winget install ffmpeg\n"
            "  Linux (apt):      sudo apt install ffmpeg\n"
            "  macOS (brew):     brew install ffmpeg"
        )
    return ffmpeg


def decode(input_path: str) -> np.ndarray:
    """Decodes any audio file to 16 kHz mono float32 in memory.

    ffmpeg outputs raw PCM (float32 little-endian) on stdout; the
    result is read directly into a NumPy array. No temp file, no
    disk I/O.

    Raises `AudioError` if ffmpeg is missing, the file is missing,
    or decoding fails.
    """
    ffmpeg = ensure_ffmpeg()
    if not os.path.isfile(input_path):
        raise AudioError(f"Input file not found: {input_path}")

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-i", input_path,
        "-ar", str(TARGET_SAMPLE_RATE),   # 16 kHz
        "-ac", str(TARGET_CHANNELS),      # mono
        "-f", "f32le",                    # float32 little-endian raw PCM
        "pipe:1",                         # to memory (stdout)
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise AudioError(
            f"ffmpeg decoding failed (exit {proc.returncode}):\n{stderr}"
        )

    # frombuffer returns a read-only view of the bytes -> copy so the
    # array is writable/contiguous (sherpa-onnx expects that).
    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        raise AudioError(
            f"No audio data decoded (empty stream?): {input_path}"
        )
    return samples


def duration_seconds(samples: np.ndarray) -> float:
    """Duration of a 16 kHz mono array in seconds."""
    return len(samples) / float(TARGET_SAMPLE_RATE)
