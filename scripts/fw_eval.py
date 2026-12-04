"""Measure faster-whisper or Parakeet on the clip: time, RSS and WER.

Runs the production path (`transcribe_faster_whisper` resp.
`transcribe_parakeet`) several times with a model loaded once, so load time and
compute time are visible separately. WER with the same normalization as
tr_eval.py, so comparable with the sttich and server measurements
(sherpa Whisper 23.8 %, faster-whisper in the WhisperX image 19.7 %).

  uv run python scripts/fw_eval.py AUDIO REFERENCE.txt
      [--engine faster-whisper|parakeet]
      [--device auto|cuda|cpu] [--threads 4] [--window 120]
      [--compute-type int8] [--batch 8] [--repeat 2]
      [--beam 5] [--no-words] [--print]

``--window 0`` computes everything in one pass instead of in windows.
``--no-words`` measures without word timestamps (time share only; without them
the engine returns coarse block segments).

``--engine`` picks the loader AND the step (default faster-whisper, as
the server). ``parakeet`` is Parakeet TDT 0.6B v3 int8
via sherpa-onnx and runs on the CPU only (docs/architecture/asr-engine.md,
"Second engine"); the first run downloads ~640 MB to
~/.cache/sttich/models/ for it. The axes ``--beam``, ``--compute-type``,
``--batch`` and ``--no-words`` mean nothing with parakeet and are rejected
instead of silently going nowhere.

``--device`` goes 1:1 to the loader, i.e. to CTranslate2 (asr-engine.md, AE-1:
the start configuration reaches only the loader). ``auto`` takes CUDA if driver
and cu12 wheels are there, otherwise the CPU — the ``[device]`` line therefore
names requested AND resolved device, so a CPU measurement is not accidentally a
GPU number.

``--beam`` is a pure MEASUREMENT axis for this run; in production beam 5 applies
(asr-engine.md: greedy cost 5 points on the GPU, 24.4 % against 19.9 %).
CAUTION when interpreting: ``--beam`` sets ``beam_size``, not ``best_of`` (that
stays 5). If Whisper falls back to a higher temperature, it keeps sampling 5
candidates — ``--beam 1`` is therefore "greedy in the normal case".
"""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # tr_eval

from sttich import audio, models  # noqa: E402
from sttich import transcribe as T  # noqa: E402
from sttich.cli import _force_utf8_output  # noqa: E402
from sttich.progress import format_mmss, format_rtf  # noqa: E402
from tr_eval import _normalize, _read_reference, _wer  # noqa: E402

# The measurable server engines, default first — the same set as
# ``server.ENGINES`` (asr-engine.md, "Second engine"). Also the ``choices``
# of ``--engine`` in both measurement scripts.
ENGINES: tuple[str, ...] = ("faster-whisper", "parakeet")


def build_parser() -> argparse.ArgumentParser:
    """The CLI — its own seam so a test can check it without a run."""
    parser = argparse.ArgumentParser(
        description="faster-whisper/Parakeet: time + WER against a reference.")
    parser.add_argument("audio")
    parser.add_argument("reference")
    parser.add_argument("--window", type=float, default=T.FW_WINDOW_SECONDS)
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--batch", type=int, default=T.FW_BATCH_SIZE)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--engine", choices=ENGINES, default=ENGINES[0],
        help="Engine for loader and step (default faster-whisper). parakeet "
             "is sherpa-onnx and runs on the CPU only; --beam, "
             "--compute-type, --batch and --no-words do not apply there.")
    parser.add_argument(
        "--device", choices=["auto", "cuda", "cpu"], default="auto",
        help="Device for the loader (CTranslate2). auto takes CUDA if available, else CPU.")
    parser.add_argument(
        "--beam", type=int, default=T.FW_BEAM_SIZE,
        help="MEASUREMENT AXIS: beam_size for this run only. In production beam 5 "
             "applies (asr-engine.md). --beam 1 is greedy in the normal case, best_of stays 5.")
    parser.add_argument("--no-words", action="store_true")
    parser.add_argument("--print", action="store_true")
    return parser


def rejected_axes(args) -> list[str]:
    """Which faster-whisper axis means nothing with this engine? Pure.

    Returns [] for every engine except parakeet, otherwise one plain-text line
    per violated axis. Prints nothing and raises nothing — ``main()`` turns it
    into ``parser.error(...)``, i.e. code 2, BEFORE any loader and any asset.

    WHY (the most expensive silent error): ``measure_axes`` attaches a wrapper
    to ``pipeline.transcribe``. A sherpa recognizer has no ``transcribe``, so
    Python simply creates the attribute, nobody calls it — and the report still
    says ``beam=1``. A ``--compute-type float32`` would be just as silent, since
    it never reaches the recognizer loader (asr-engine.md, "Second engine": only
    ``num_threads`` reaches it). ``--batch`` would not even be silent:
    ``transcribe_parakeet`` has no ``batch_size`` and would abort in the middle
    of the measurement with a TypeError.

    ``beam``, ``batch`` and ``no_words`` are read via ``getattr`` with the
    canonical value as fallback, because stream_sim.py has no ``--beam`` and no
    ``--no-words``.
    """
    if args.engine != "parakeet":
        return []
    rejected: list[str] = []
    if args.device == "cuda":
        rejected.append("--device cuda (Parakeet runs on the CPU only, sherpa has "
                        "no CUDA provider in the build; asr-engine.md)")
    if args.compute_type != "int8":
        rejected.append(f"--compute-type {args.compute_type} (the int8 is baked into the "
                        "weights, the switch does not reach the loader; asr-engine.md)")
    if getattr(args, "beam", T.FW_BEAM_SIZE) != T.FW_BEAM_SIZE:
        rejected.append(f"--beam {args.beam} (Parakeet decodes with greedy_search, "
                        "modified_beam_search hallucinates; asr-engine.md)")
    if getattr(args, "batch", T.FW_BATCH_SIZE) != T.FW_BATCH_SIZE:
        rejected.append(f"--batch {args.batch} (transcribe_parakeet knows no "
                        "batch_size, one block is one pass; asr-engine.md)")
    if getattr(args, "no_words", False):
        rejected.append("--no-words (Parakeet always delivers token times, the "
                        "splitter cuts the segments from them; asr-engine.md)")
    return rejected


def resolve_models(args, *, download=models.download, resolve=models.resolve_paths):
    """The model paths of the chosen engine — downloads first for parakeet.

    WHY the download (as in ``server.Engine``): the Parakeet model is not
    necessarily in the cache, and ``resolve_paths(engine="parakeet")`` then ends
    with FileNotFoundError. Without the download the first measurement at the
    edge would abort with a setup hint instead of a number (~640 MB from the
    sherpa releases, docs/architecture/operations.md).
    """
    if args.engine == "parakeet":
        download(["parakeet"])
    return resolve(engine=args.engine)


def load_pipeline(args, paths=None, *, load=T.load_faster_whisper,
                  recognizer_load=T._build_recognizer):
    """Loads the engine object from the start configuration — nothing more.

    WHY (AE-1, asr-engine.md): the start configuration reaches only the loader.
    That is why there is no ``batch_size``, no ``beam`` and no window here; they
    go to the decode call and never to the loader. With parakeet, ``device`` and
    ``compute_type`` do NOT reach it at all (AE-4/AE-5) — the call shape is the
    same as in ``server.Engine``, so service and measurement tool do not have two
    shapes of the same seam.
    """
    if args.engine == "parakeet":
        return recognizer_load(paths, num_threads=args.threads)
    return load(compute_type=args.compute_type, num_threads=args.threads, device=args.device)


def engine_step(args, *, fw=T.transcribe_faster_whisper, parakeet=T.transcribe_parakeet):
    """The engine's step and its OWN keywords: ``(fn, extra)``.

    WHY a bag instead of a fixed ``batch_size``: the step contract
    (asr-engine.md) names only ``language``, ``num_threads``, ``pipeline``,
    ``window_seconds`` and ``run`` as shared keywords. ``batch_size`` is a
    faster-whisper axis; ``transcribe_parakeet(..., batch_size=8)`` ends with a
    TypeError.
    """
    if args.engine == "parakeet":
        return parakeet, {}
    return fw, {"batch_size": args.batch}


def load_line(args, seconds: float) -> str:
    """One report line: which model, and how long loading it took.

    NAMES NO RSS: the load time is fixed as soon as the loader returns, the
    memory high-water mark is not (``rss_line``).
    """
    model = T.PARAKEET_MODEL if args.engine == "parakeet" else T.FW_MODEL
    return f"[load] {model} {args.compute_type} in {seconds:.1f}s"


def max_rss_mib(*, getrusage=resource.getrusage) -> float:
    """High-water mark of the process in MiB.

    ``ru_maxrss`` is in KiB on Linux, not bytes (measured: a bare python3
    reports ~15900, i.e. 15.5 MiB) — the bench.py template divides by 1024 the
    same way. The keyword argument is the seam, so a scaffold can check the
    division without real process state.
    """
    return getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def rss_line(rss_mib: float) -> str:
    """A SEPARATE report line for the high-water mark — not the load line.

    WHY (docs/architecture/testing.md: the template says WHAT is measured):
    the bench.py template reads ``ru_maxrss`` only AFTER the loop over all
    blocks. Read right after the loader, the number would be the model without
    the buffers of a decode pass — smaller, under the same label, and as a
    reference value in asr-engine.md no longer distinguishable from the right
    one. That is why every caller prints it only when ALL passes are done.
    """
    return (f"[rss] max RSS {rss_mib:.0f} MiB"
            " (high-water mark of the process after all passes)")


def measure_axes(pipeline, *, beam: int = T.FW_BEAM_SIZE, words: bool = True):
    """Puts the measurement axes as a call wrapper over ``pipeline.transcribe``.

    WHY: ``transcribe_faster_whisper`` wires ``beam_size=FW_BEAM_SIZE`` fixed
    into the call and raises a TypeError for ``beam_size=`` — the wrapper is the
    only way to set the axis without changing a byte in sttich/, and exactly
    that makes it a pure MEASUREMENT axis: server and cli never see it. With the
    default values the plain call arrives at the bottom.

    ONLY for faster-whisper: a sherpa recognizer has no ``transcribe``, the
    wrapper would land there on a new attribute that nobody calls (which is why
    ``rejected_axes`` already rejects the axes at the parser).
    """
    orig = pipeline.transcribe
    pipeline.transcribe = lambda audio_, **kw: orig(
        audio_, **{**kw, "beam_size": beam, "word_timestamps": words})
    return pipeline


def device_line(pipeline, requested: str, engine: str = "faster-whisper") -> str:
    """One report line: requested AND resolved device.

    WHY: ``auto`` resolves differently per machine — an auto run on a GPU server
    measures its GPU, and its number must not wander into asr-engine.md as
    a CPU reference. The chain ``pipeline.model.model`` is the inner life of
    faster-whisper 1.2.1, hence ``getattr`` with a fallback: an upgrade makes
    this line blurry but does not abort the measurement. Do NOT use
    ``ctranslate2.get_supported_compute_types`` — that raises on a machine
    without a matching CUDA driver.

    With parakeet NO attribute is read at all: sherpa has no device chain, the
    value is true by construction (asr-engine.md, "Second engine"), and an
    "unbekannt" here would not be imprecision, it would be wrong.
    """
    if engine == "parakeet":
        return (f"[device] requested {requested} -> cpu"
                " · engine parakeet · compute_type int8 (in the weights)")
    ct2 = getattr(getattr(pipeline, "model", None), "model", None)
    return (f"[device] requested {requested} -> {getattr(ct2, 'device', 'unbekannt')}"
            f" · compute_type {getattr(ct2, 'compute_type', 'unbekannt')}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    rejected = rejected_axes(args)
    if rejected:
        # BEFORE _force_utf8_output, resolve_models, audio.decode and any loader:
        # an axis without effect should end at the input, not in the measurement.
        parser.error("with --engine parakeet these do not apply: " + "; ".join(rejected))
    _force_utf8_output()

    mp = resolve_models(args)
    samples = audio.decode(args.audio)
    clip_secs = audio.duration_seconds(samples)

    t0 = time.perf_counter()
    pipe = load_pipeline(args, mp)
    print(load_line(args, time.perf_counter() - t0))
    print(device_line(pipe, args.device, args.engine))
    step, extra = engine_step(args)
    if args.engine == "faster-whisper":
        measure_axes(pipe, beam=args.beam, words=not args.no_words)

    segs: list[T.TranscriptSegment] = []
    for run in range(1, args.repeat + 1):
        t0 = time.perf_counter()
        segs = step(
            samples, mp, num_threads=args.threads, pipeline=pipe,
            window_seconds=args.window or None, **extra,
        )
        dt = time.perf_counter() - t0
        print(f"[run {run}] {format_mmss(clip_secs)} audio in {dt:.1f}s · "
              f"{format_rtf(clip_secs, dt)} · {len(segs)} segments")

    # Exactly ONCE, and only here: the high-water mark is for the process
    # AFTER all passes (rss_line, bench.py template).
    print(rss_line(max_rss_mib()))

    hyp_text = " ".join(s.text for s in segs)
    if args.print:
        print("\n--- Transcript ---\n" + hyp_text + "\n")

    ref = _normalize(_read_reference(args.reference))
    hyp = _normalize(hyp_text)
    wer, s, d, ins, n = _wer(ref, hyp)
    print(f"[config] engine={args.engine} window={args.window or None} batch={args.batch}"
          f" words={not args.no_words} beam={args.beam} device={args.device}")
    print(f">>> WER: {wer:.1f}%   (subst {s}, del {d}, ins {ins}; ref {n} / hyp {len(hyp)} words)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
