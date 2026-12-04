"""Measures the diarization accuracy against a reference (Word/Azure export).

Parses the reference (lines ``HH:MM:SS Speaker N`` + text line), runs the
production diarization and computes a time-weighted hit rate: every 0.1 s frame
gets the reference speaker and our cluster; via an optimal cluster->speaker
assignment (Hungarian) this yields the fraction of correctly labelled time.
Additionally: detected vs. true speaker count.

  uv run python scripts/diar_ref_eval.py AUDIO REFERENCE.txt [--speakers N]
      [--start S --duration D]

The reference is read only for timestamps + ``Speaker N``; the German text
(possibly with broken encoding) is irrelevant.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sttich import audio, models  # noqa: E402
from sttich.cli import _force_utf8_output  # noqa: E402
from sttich.diarize import diarize  # noqa: E402

_REF_LINE = re.compile(r"^(\d{2}):(\d{2}):(\d{2})\s+Speaker\s+(\d+)\s*$")
FRAME = 0.1  # s resolution for the scoring


def _parse_reference(path: str) -> list[tuple[float, int]]:
    """Reads (start_s, speaker_num) per utterance; tolerant of the encoding."""
    out: list[tuple[float, int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _REF_LINE.match(line.strip())
            if m:
                h, mi, s, spk = (int(g) for g in m.groups())
                out.append((h * 3600 + mi * 60 + s, spk))
    out.sort()
    return out


def _labels_at(frames: np.ndarray, intervals: list[tuple[float, float, int]]) -> np.ndarray:
    """Assigns the label of the covering interval to each frame (-1 otherwise)."""
    lab = np.full(frames.shape, -1, dtype=int)
    for s, e, k in intervals:
        lab[(frames >= s) & (frames < e)] = k
    return lab


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure diarization against a reference.")
    parser.add_argument("audio")
    parser.add_argument("reference")
    parser.add_argument("--speakers", type=int, default=None)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    _force_utf8_output()

    mp = models.resolve_paths()
    sr = audio.TARGET_SAMPLE_RATE
    samples = audio.decode(args.audio)
    i0 = int(args.start * sr)
    i1 = len(samples) if args.duration is None else min(len(samples), i0 + int(args.duration * sr))
    clip = samples[i0:i1]
    clip_len = len(clip) / sr

    # Reference -> intervals (end = next start, the last one up to the clip end)
    ref = _parse_reference(args.reference)
    ref = [(t - args.start, spk) for t, spk in ref if args.start <= t < args.start + clip_len]
    ref_intervals: list[tuple[float, float, int]] = []
    for idx, (t, spk) in enumerate(ref):
        end = ref[idx + 1][0] if idx + 1 < len(ref) else clip_len
        ref_intervals.append((t, end, spk))
    true_speakers = sorted({spk for _, _, spk in ref_intervals})

    segments = diarize(clip, mp, num_speakers=args.speakers, num_threads=args.threads)
    pred_intervals = [(s.start, s.end, s.speaker) for s in segments]
    pred_clusters = sorted({c for _, _, c in pred_intervals})

    frames = np.arange(0, clip_len, FRAME)
    ref_lab = _labels_at(frames, ref_intervals)
    pred_lab = _labels_at(frames, pred_intervals)

    valid = ref_lab >= 0
    n_valid = int(valid.sum())

    # Confusion ref x pred, then optimal assignment (Hungarian, max overlap)
    r_index = {r: i for i, r in enumerate(true_speakers)}
    c_index = {c: j for j, c in enumerate(pred_clusters)}
    conf = np.zeros((len(true_speakers), len(pred_clusters)), dtype=int)
    for rf, pf in zip(ref_lab[valid], pred_lab[valid]):
        if pf >= 0:
            conf[r_index[rf], c_index[pf]] += 1

    from scipy.optimize import linear_sum_assignment

    rows, cols = linear_sum_assignment(-conf)
    matched = int(conf[rows, cols].sum())
    acc = 100.0 * matched / n_valid if n_valid else 0.0
    mapping = {pred_clusters[c]: true_speakers[r] for r, c in zip(rows, cols)}

    print(f"\n[ref]  {len(true_speakers)} speakers: {true_speakers}   ({len(ref_intervals)} utterances)")
    print(f"[pred] {len(pred_clusters)} clusters:  {[c + 1 for c in pred_clusters]}   "
          f"({len(pred_intervals)} segments)   speakers={args.speakers or 'auto'}")
    print(f"[map]  cluster->ref-speaker: {{ {', '.join(f'{c+1}->{r}' for c, r in mapping.items())} }}")
    # Per-utterance hit rate (each utterance weighted equally, majority cluster)
    utt_ok = 0
    utt_total = 0
    for s, e, spk in ref_intervals:
        sel = (frames >= s) & (frames < e)
        if not sel.any():
            continue
        utt_total += 1
        clusters = pred_lab[sel]
        clusters = clusters[clusters >= 0]
        if clusters.size == 0:
            continue
        vals, counts = np.unique(clusters, return_counts=True)
        majority = int(vals[int(np.argmax(counts))])
        if mapping.get(majority) == spk:
            utt_ok += 1
    utt_acc = 100.0 * utt_ok / utt_total if utt_total else 0.0

    print(f"\n>>> time-weighted hit rate: {acc:.1f}%  ({matched}/{n_valid} frames)")
    print(f">>> per-utterance hit rate: {utt_acc:.1f}%  ({utt_ok}/{utt_total} utterances)")
    count_ok = "OK" if len(pred_clusters) == len(true_speakers) else "MISMATCH"
    print(f">>> speaker count: detected {len(pred_clusters)} vs. true {len(true_speakers)}  [{count_ok}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
