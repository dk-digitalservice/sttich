"""Measures the transcription WER against a reference (Word/Azure export, cp1252).

Runs the production transcription, joins the text and compares it word by word
(Levenshtein) with the reference. Allows overriding the block length
(``--block-max``) to measure the effect of the 180s chunking against a
single-pass run (Whispering-Lead).

  uv run python scripts/tr_eval.py AUDIO REFERENCE.txt [--block-max S] [--start S --duration D]

The reference is read as UTF-8 or cp1252; timestamp/header lines are ignored.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sttich import audio, models  # noqa: E402
from sttich import transcribe as T  # noqa: E402
from sttich.cli import _force_utf8_output  # noqa: E402

_TS = re.compile(r"^(\d{2}):(\d{2}):(\d{2})\s+Speaker\s+\d+\s*$")
_SKIP = {"audio file", "transcript"}
_WORD = re.compile(r"[0-9a-zäöüß]+")


def _normalize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


_AUDIO_SUFFIXES = (".m4a", ".wav", ".mp3", ".mp4", ".ogg", ".opus", ".flac")


def _read_reference(path: str, start: float = 0.0, end: float | None = None) -> str:
    """Reads a Word/Azure transcript export as running text.

    Depending on the path, Word exports cp1252 or UTF-8; guessed wrong, all
    umlauts fall apart and the WER seemingly rises. So try UTF-8 first.
    Headers, timestamp/speaker lines and the file name line are dropped.

    With ``start``/``end`` (seconds) only the utterances whose timestamp lies in
    ``[start, end)`` remain. The cut happens at whole utterances, so the edges of
    the excerpt are imprecise.
    """
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")

    out: list[str] = []
    t = 0.0
    for line in text.splitlines():
        s = line.strip()
        if m := _TS.match(s):
            h, mi, se = (int(g) for g in m.groups())
            t = h * 3600 + mi * 60 + se
            continue
        if not s or s.lower() in _SKIP:
            continue
        if s.lower().endswith(_AUDIO_SUFFIXES):
            continue
        if t < start or (end is not None and t >= end):
            continue
        out.append(s)
    return " ".join(out)


def _wer(ref: list[str], hyp: list[str]) -> tuple[float, int, int, int, int]:
    """Word Levenshtein. Returns (WER%, S, D, I, N)."""
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=int)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    # Backtrace for S/D/I
    i, j, s, d, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                s += 1
            i, j = i - 1, j - 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    wer = 100.0 * (s + d + ins) / n if n else 0.0
    return wer, s, d, ins, n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transcription WER against a reference.")
    parser.add_argument("audio")
    parser.add_argument("reference")
    parser.add_argument("--block-max", type=float, default=None, help="override BLOCK_MAX_SECONDS")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    _force_utf8_output()

    if args.block_max is not None:
        T.BLOCK_MAX_SECONDS = args.block_max

    mp = models.resolve_paths()
    sr = audio.TARGET_SAMPLE_RATE
    samples = audio.decode(args.audio)
    i0 = int(args.start * sr)
    i1 = len(samples) if args.duration is None else min(len(samples), i0 + int(args.duration * sr))
    clip = samples[i0:i1]

    segs = T.transcribe(clip, mp, num_threads=args.threads)
    hyp_text = " ".join(s.text for s in segs)
    ref_text = _read_reference(args.reference)

    ref_words = _normalize(ref_text)
    hyp_words = _normalize(hyp_text)
    wer, s, d, ins, n = _wer(ref_words, hyp_words)

    block = args.block_max if args.block_max is not None else T.BLOCK_MAX_SECONDS
    print(f"\n[config] block_max={block}s  segments={len(segs)}"
          f"  ref_words={n}  hyp_words={len(hyp_words)}")
    print(f">>> WER: {wer:.1f}%   (Subst {s}, Del {d}, Ins {ins})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
