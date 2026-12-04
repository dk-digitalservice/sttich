"""sttich CLI — entry point and pipeline orchestration."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import __version__, audio, diarize, merge, models, output, transcribe
from . import glossary as gloss
from .progress import ParallelProgressBar, ProgressBar, format_mmss, format_rtf


def _force_utf8_output() -> None:
    """Switches stdout/stderr to UTF-8 (where possible).

    The Windows console defaults to cp1252; characters like ``→``/``✓`` or
    transcribed umlauts otherwise break ``print()`` with UnicodeEncodeError.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):  # pragma: no cover - environment-dependent
                pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sttich",
        description="Local meeting transcription with speaker separation (offline).",
    )
    parser.add_argument("audio", help="Input audio file (MP3, WAV, M4A, OGG, ...)")
    parser.add_argument(
        "--output",
        help="Target folder or full file path (.md). "
        "Default: next to the input file.",
    )
    parser.add_argument("--prefix", default="", help="Prefix for the file name")
    parser.add_argument(
        "--suffix", default="", help="Suffix for the file name (before .md)"
    )
    parser.add_argument(
        "--prefix-date",
        action="store_true",
        help="Prepend the date to the file name",
    )
    parser.add_argument(
        "--date",
        help="Meeting date (YYYY-MM-DD); otherwise derived from the file name or today",
    )
    parser.add_argument(
        "--speakers",
        type=int,
        help="Expected number of speakers (improves the diarization)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU threads for the inference (default: ~80%% of the cores, max 12)",
    )
    parser.add_argument(
        "--parallel", "-p",
        action="store_true",
        help="Run transcription and diarization at the same time "
        "(diarization 2 threads, transcription the rest)",
    )
    parser.add_argument(
        "--engine",
        choices=("whisper", "parakeet", "faster-whisper"),
        default=models.DEFAULT_ENGINE,
        help="Transcription engine (default: whisper — best quality; "
        "parakeet is faster; faster-whisper with beam search and GPU, "
        "needs the faster-whisper extra)",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="Compute precision for faster-whisper (CTranslate2), e.g. int8, "
        "float32 (default: int8 — runs on CPU and Pascal GPUs)",
    )
    parser.add_argument(
        "--glossary-file",
        default=None,
        help="Glossary file with proper names, one line per entry "
        "('Correct = Variant1, Variant2'); is read once",
    )
    parser.add_argument(
        "--glossary",
        default=None,
        help="Proper names directly, ';'-separated (same form as the file) — "
        "extends the file",
    )
    parser.add_argument("--version", action="version", version=f"sttich {__version__}")
    return parser


def _default_threads() -> int:
    """Default thread count: ~80 % of the logical cores, capped at 12.

    Only applies when ``--threads`` is not set. The cap at 12 avoids gaining
    nothing or even losing throughput beyond the physical cores
    (hyper-threading) with compute-bound inference.
    """
    cpu = os.cpu_count() or 4
    return max(1, min(12, int(cpu * 0.8)))


def _parallel_split(threads: int) -> tuple[int, int]:
    """Thread split for the parallel mode: (transcription, diarization).

    The diarization is cheap and always gets 2 threads (1 with very few), the
    expensive transcription gets the rest — so the diarization runs along "in
    the background" instead of slowing the transcription down with a 50/50
    split.
    """
    diar = 2 if threads > 2 else 1
    return max(1, threads - diar), diar


def _resolve_engine(requested: str):
    """Resolves the models for the requested engine.

    Falls back gracefully to another installed engine if the requested one is
    not installed (e.g. with a selective setup).
    Returns ``(engine, model_paths)``.
    """
    try:
        return requested, models.resolve_paths(engine=requested)
    except FileNotFoundError:
        available = models.installed_engines()
        if len(available) == 1 and available[0] != requested:
            alt = available[0]
            print(
                f"Note: engine '{requested}' is not installed — "
                f"using '{alt}' instead.",
                file=sys.stderr,
            )
            return alt, models.resolve_paths(engine=alt)
        raise


def _load_glossary(glossary_file: str | None,
                   glossary: str | None) -> list[gloss.Entry]:
    """Entries from parameter and file, merged as in the server (glossary.md).

    The file is read EXACTLY ONCE — no ``FileGlossary``, no mtime:
    a run is a run. The function catches NOTHING; ``GlossaryError``
    (broken grammar), ``OSError`` (file missing) and ``UnicodeDecodeError``
    (not UTF-8) go to the caller.
    """
    request = gloss.parse_param(glossary) if glossary else []
    from_file = (gloss.parse_file(Path(glossary_file).read_text(encoding="utf-8"))
                 if glossary_file else [])
    return gloss.merge(request, from_file)


def main(argv: list[str] | None = None) -> int:
    _force_utf8_output()
    parser = _build_parser()
    args = parser.parse_args(argv)

    threads = args.threads if args.threads is not None else _default_threads()

    input_path = args.audio
    if not Path(input_path).is_file():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    entries: list = []
    if args.glossary_file or args.glossary:
        # ONLY with the switch: an unconditional INFO configuration would
        # change the stderr output of every run (faster-whisper logs at
        # INFO) — "byte for byte as today without the two switches" would then
        # no longer hold. And BEFORE ``gloss.merge``, whose warnings would
        # otherwise disappear.
        logging.basicConfig(
            level=logging.INFO,
            stream=sys.stderr,
            format="%(levelname)s %(name)s: %(message)s",
        )
        try:
            entries = _load_glossary(args.glossary_file, args.glossary)
        except (gloss.GlossaryError, OSError, UnicodeDecodeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    # Check the models before long work starts.
    try:
        engine, model_paths = _resolve_engine(args.engine)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    audio_name = Path(input_path).name
    meeting_date = output.derive_date(input_path, args.date)

    out_path = output.build_output_path(
        input_path=input_path,
        output=args.output,
        prefix=args.prefix,
        suffix=args.suffix,
        prefix_date=args.prefix_date,
        meeting_date=meeting_date,
    )

    try:
        print(f"[1/3] Decoding audio... ({audio_name} → 16kHz mono float32)")
        t_start = time.perf_counter()
        samples = audio.decode(input_path)
        audio_seconds = audio.duration_seconds(samples)
        duration_min = int(round(audio_seconds / 60))

        if args.parallel:
            tr_threads, diar_threads = _parallel_split(threads)
            print(
                f"[2+3/3] Transcription ({engine}, {tr_threads}T) + Diarization "
                f"({diar_threads}T) in parallel ({duration_min} min audio)"
            )
            pbar = ParallelProgressBar(f"[2/3] Transcription ({engine})", "[3/3] Diarization")
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_tr = pool.submit(
                    transcribe.transcribe_engine,
                    samples, model_paths,
                    engine=engine,
                    num_threads=tr_threads,
                    compute_type=args.compute_type,
                    on_block=pbar.updater(0),
                )
                fut_di = pool.submit(
                    diarize.diarize,
                    samples, model_paths,
                    num_speakers=args.speakers,
                    num_threads=diar_threads,
                    on_progress=pbar.updater(1),
                )
                transcript = fut_tr.result()
                speakers = fut_di.result()
            pbar.finish()
            dt = time.perf_counter() - t0
            print(
                f"      ✓ {format_mmss(audio_seconds)} audio in {dt:.1f}s · "
                f"{format_rtf(audio_seconds, dt)}"
            )
        else:
            print(f"[2/3] Transcribing... ({engine}, {threads}T, {duration_min} min audio)")
            bar = ProgressBar(f"[2/3] Transcription ({engine})")
            t0 = time.perf_counter()
            transcript = transcribe.transcribe_engine(
                samples,
                model_paths,
                engine=engine,
                num_threads=threads,
                on_block=bar.update,
                compute_type=args.compute_type,
            )
            bar.finish()
            dt = time.perf_counter() - t0
            print(
                f"      ✓ {format_mmss(audio_seconds)} audio in {dt:.1f}s · "
                f"{format_rtf(audio_seconds, dt)}"
            )

            print("[3/3] Diarizing...")
            bar = ProgressBar("[3/3] Diarization")
            t0 = time.perf_counter()
            speakers = diarize.diarize(
                samples,
                model_paths,
                num_speakers=args.speakers,
                num_threads=threads,
                on_progress=bar.update,
            )
            bar.finish()
            dt = time.perf_counter() - t0
            print(
                f"      ✓ {format_mmss(audio_seconds)} audio in {dt:.1f}s · "
                f"{format_rtf(audio_seconds, dt)}"
            )
    except (audio.AudioError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    merged = merge.assign_speakers(transcript, speakers)

    now = datetime.now().replace(microsecond=0)
    meta = {
        "created": now.isoformat(),
        "modified": meeting_date.isoformat(),
        "meeting_date": meeting_date.isoformat(),
        "audio_file": audio_name,
        "duration_min": duration_min,
        "speaker_count": merge.speaker_count(merged),
    }

    content = output.build_markdown(merged, meta, glossary=entries)
    output.write_markdown(out_path, content)

    total_dt = time.perf_counter() - t_start
    print(
        f"✓ Done → {out_path}  ·  total {total_dt:.1f}s · "
        f"{format_rtf(audio_seconds, total_dt)}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
