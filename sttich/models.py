"""Model download and cache management.

All models live outside the project folder under
``~/.cache/sttich/models/`` so that later tools can
reuse them. The models come from the official sherpa-onnx
GitHub releases (no HuggingFace token needed).
"""

from __future__ import annotations

import contextlib
import os
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CACHE_DIR = Path.home() / ".cache" / "sttich" / "models"


@dataclass(frozen=True)
class ModelSpec:
    """Describes a downloadable model artifact."""

    key: str
    url: str
    kind: str  # "archive" (tar.bz2), "file" (.onnx directly) or "files"
    # Path(s) relative to CACHE_DIR that must exist after the download.
    # For "files", ``url`` is the base URL and each entry is at the same
    # time the file path under that base (directory + file name).
    expected: tuple[str, ...]


# Official sherpa-onnx release artifacts (as of 2026).
_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

_PARAKEET_DIR = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
_WHISPER_DIR = "sherpa-onnx-whisper-turbo"

# Parakeet TDT v3 (ONNX INT8): fast (~8x real-time CPU), 25 languages.
PARAKEET_SPEC = ModelSpec(
    key="parakeet",
    url=f"{_BASE}/asr-models/{_PARAKEET_DIR}.tar.bz2",
    kind="archive",
    expected=(
        f"{_PARAKEET_DIR}/encoder.int8.onnx",
        f"{_PARAKEET_DIR}/decoder.int8.onnx",
        f"{_PARAKEET_DIR}/joiner.int8.onnx",
        f"{_PARAKEET_DIR}/tokens.txt",
    ),
)

# Whisper large-v3-turbo (ONNX INT8): measured on German far-field audio to
# have clearly better word quality than Parakeet (WER 24% vs 31% vs the
# reference), but slower (~3x real-time CPU). Default engine of this
# pipeline.
WHISPER_SPEC = ModelSpec(
    key="whisper",
    url=f"{_BASE}/asr-models/{_WHISPER_DIR}.tar.bz2",
    kind="archive",
    expected=(
        f"{_WHISPER_DIR}/turbo-encoder.int8.onnx",
        f"{_WHISPER_DIR}/turbo-decoder.int8.onnx",
        f"{_WHISPER_DIR}/turbo-tokens.txt",
    ),
)

# Moonshine Streaming Tiny, German (quantized .ort, 27 M parameters, ~32 MB):
# fallback engine for machines with little RAM, server-only
# (docs/architecture/asr-engine.md, "Third engine"). Does not come from the
# sherpa releases, but as individual files from download.moonshine.ai;
# sherpa-onnx cannot do the streaming architecture, inference runs with
# plain onnxruntime (sttich/moonshine.py).
_MOONSHINE_DIR = "moonshine-tiny-streaming-de-26_08_24"
MOONSHINE_SPEC = ModelSpec(
    key="moonshine",
    url="https://download.moonshine.ai/model/tiny-streaming-de/quantized_26_08_24",
    kind="files",
    expected=tuple(
        f"{_MOONSHINE_DIR}/{name}"
        for name in (
            "adapter.ort", "cross_kv.ort", "decoder_kv.ort", "encoder.ort",
            "frontend.model.ort", "frontend.weights.ort",
            "streaming_config.json", "tokenizer.bin",
        )
    ),
)

VAD_SPEC = ModelSpec(
    key="vad",
    url=f"{_BASE}/asr-models/silero_vad.onnx",
    kind="file",
    expected=("silero_vad.onnx",),
)

EMBEDDING_SPEC = ModelSpec(
    key="embedding",
    url=f"{_BASE}/speaker-recongition-models/nemo_en_titanet_small.onnx",
    kind="file",
    expected=("nemo_en_titanet_small.onnx",),
)

# Always required (diarization + VAD chunking for the transcription).
CORE_MODELS: tuple[ModelSpec, ...] = (VAD_SPEC, EMBEDDING_SPEC)
# Selectable transcription engines (install at least one).
ENGINE_MODELS: dict[str, ModelSpec] = {
    "whisper": WHISPER_SPEC,
    "parakeet": PARAKEET_SPEC,
    "moonshine": MOONSHINE_SPEC,
}
# Engines for the server only: the CLI does not know them and must never
# fall back to them in the friendly fallback (cli._resolve_engine).
SERVER_ONLY_ENGINES: tuple[str, ...] = ("moonshine",)
# Engines whose ASR model does not come from the sherpa releases:
# faster-whisper fetches its CTranslate2 model itself from HuggingFace on
# first use (under ``CACHE_DIR/faster-whisper``). Only the core models are
# required here.
EXTERNAL_ENGINES: tuple[str, ...] = ("faster-whisper",)
# Default engine: quality over speed.
DEFAULT_ENGINE = "whisper"


@dataclass(frozen=True)
class ModelPaths:
    """Resolved, absolute paths. Core (vad/embedding) always set;
    engine fields only for the resolved engine, None otherwise."""

    vad: str
    embedding: str
    # Parakeet
    encoder: str | None = None
    decoder: str | None = None
    joiner: str | None = None
    tokens: str | None = None
    # Whisper
    whisper_encoder: str | None = None
    whisper_decoder: str | None = None
    whisper_tokens: str | None = None
    # Moonshine: directory with the .ort files, config and tokenizer
    moonshine_dir: str | None = None


def models_dir() -> Path:
    """Returns the model cache directory (created on demand)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def _is_present(spec: ModelSpec) -> bool:
    return all((CACHE_DIR / rel).is_file() for rel in spec.expected)


def resolve_paths(engine: str | None = None) -> ModelPaths:
    """Returns the absolute model paths.

    ``engine=None`` only validates the core models (VAD + embedding) —
    enough for pure diarization. With an ``engine``
    ("whisper"/"parakeet") its transcription models are additionally
    required and set into the matching fields; external engines
    (``EXTERNAL_ENGINES``) only need the core models. Raises
    `FileNotFoundError` with a setup hint if something is missing.
    """
    missing = [s for s in CORE_MODELS if not _is_present(s)]
    if engine is not None and engine not in EXTERNAL_ENGINES:
        if engine not in ENGINE_MODELS:
            allowed = ", ".join((*ENGINE_MODELS, *EXTERNAL_ENGINES))
            raise ValueError(f"Unknown engine: {engine!r} (allowed: {allowed})")
        if not _is_present(ENGINE_MODELS[engine]):
            missing.append(ENGINE_MODELS[engine])
    if missing:
        keys = ", ".join(s.key for s in missing)
        raise FileNotFoundError(
            f"Models missing ({keys}). Please run the setup once:\n"
            f"  python install.py\n"
            f"Cache directory: {CACHE_DIR}"
        )

    paths: dict[str, str] = {
        "vad": str(CACHE_DIR / "silero_vad.onnx"),
        "embedding": str(CACHE_DIR / "nemo_en_titanet_small.onnx"),
    }
    if engine == "parakeet":
        asr = CACHE_DIR / _PARAKEET_DIR
        paths.update(
            encoder=str(asr / "encoder.int8.onnx"),
            decoder=str(asr / "decoder.int8.onnx"),
            joiner=str(asr / "joiner.int8.onnx"),
            tokens=str(asr / "tokens.txt"),
        )
    elif engine == "whisper":
        w = CACHE_DIR / _WHISPER_DIR
        paths.update(
            whisper_encoder=str(w / "turbo-encoder.int8.onnx"),
            whisper_decoder=str(w / "turbo-decoder.int8.onnx"),
            whisper_tokens=str(w / "turbo-tokens.txt"),
        )
    elif engine == "moonshine":
        paths.update(moonshine_dir=str(CACHE_DIR / _MOONSHINE_DIR))
    return ModelPaths(**paths)


def installed_engines() -> list[str]:
    """CLI engines whose models are fully present in the cache (default first)."""
    return [e for e in ENGINE_MODELS
            if e not in SERVER_ONLY_ENGINES and _is_present(ENGINE_MODELS[e])]


def _download(url: str, dest: Path) -> None:
    """Downloads a URL to `dest` (with a simple progress display)."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    def _report(block_num: int, block_size: int, total: int) -> None:
        if total <= 0:
            return
        done = min(block_num * block_size, total)
        pct = done * 100 // total
        mb = done / (1024 * 1024)
        total_mb = total / (1024 * 1024)
        sys.stdout.write(f"\r    {pct:3d}%  ({mb:6.1f} / {total_mb:.1f} MB)")
        sys.stdout.flush()

    tmp_fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), suffix=".part")
    os.close(tmp_fd)
    tmp = Path(tmp_name)
    # Own User-Agent: download.moonshine.ai answers the default
    # "Python-urllib/…" with 403 (2026-10-07); GitHub accepts any.
    request = urllib.request.Request(url, headers={"User-Agent": "sttich"})
    try:
        with urllib.request.urlopen(request) as response, open(tmp, "wb") as out:
            total = int(response.headers.get("Content-Length") or -1)
            block_size = 1024 * 1024
            block_num = 0
            while chunk := response.read(block_size):
                out.write(chunk)
                block_num += 1
                _report(block_num, block_size, total)
        sys.stdout.write("\n")
        tmp.replace(dest)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()


def _extract_archive(archive: Path, dest_dir: Path) -> None:
    """Extracts a tar.bz2 archive into `dest_dir`."""
    with tarfile.open(archive, "r:bz2") as tar:
        tar.extractall(dest_dir, filter="data")


def download_spec(spec: ModelSpec) -> None:
    """Downloads (and extracts) a single model if it is still missing."""
    if _is_present(spec):
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    filename = spec.url.rsplit("/", 1)[-1]
    print(f"  → {spec.key}: {filename}")

    if spec.kind == "file":
        _download(spec.url, CACHE_DIR / filename)
    elif spec.kind == "files":
        for rel in spec.expected:
            if not (CACHE_DIR / rel).is_file():
                _download(f"{spec.url}/{rel.rsplit('/', 1)[-1]}", CACHE_DIR / rel)
    elif spec.kind == "archive":
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / filename
            _download(spec.url, archive)
            print("    extracting ...")
            _extract_archive(archive, CACHE_DIR)
    else:  # pragma: no cover - programmer error
        raise ValueError(f"Unknown model kind: {spec.kind}")

    if not _is_present(spec):
        raise RuntimeError(
            f"Model '{spec.key}' incomplete after download. "
            f"Expected: {', '.join(spec.expected)}"
        )


def download(engines: list[str]) -> None:
    """Downloads the core models plus the given engine models (missing only)."""
    unknown = [e for e in engines if e not in ENGINE_MODELS]
    if unknown:
        raise ValueError(f"Unknown engine(s): {', '.join(unknown)}")
    specs = list(CORE_MODELS) + [ENGINE_MODELS[e] for e in engines]
    missing = [s for s in specs if not _is_present(s)]
    if not missing:
        print(f"All required models already present in {CACHE_DIR}")
        return
    print(f"Downloading {len(missing)} model(s) to {CACHE_DIR} ...")
    for spec in missing:
        download_spec(spec)
    print("Models complete.")
