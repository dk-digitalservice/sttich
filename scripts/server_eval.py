"""Measures the sttich server against the sttich reference.

Three modes, matching the two use cases:

- ``dictation``:  POST /v1/audio/transcriptions (OpenAI compatible, without
  speaker recognition) — the way a dictation client talks to the server.
- ``job``:     POST /v1/jobs, poll the status until done, result as JSON —
  transcript plus speakers.
- ``stream``:  POST /v1/audio/stream — the same recording as raw PCM s16le in
  real-time pacing in ONE chunked body; measures stop to text (body end to
  response, locally and as the server's ``processing_seconds``) and the WER.

Measured are wall time (incl. upload), real-time factor, WER against the
reference and, in job mode, the speaker hit rates as in ``diar_ref_eval.py``.
Normalization and WER come from ``tr_eval.py``, so the numbers are comparable
with the sttich measurements (23,8 % WER Whisper-turbo CPU).

  uv run --with requests python scripts/server_eval.py AUDIO [REFERENCE.txt]
      [--mode dictation|job|stream] [--repeat 3]
      [--url http://127.0.0.1:9001] [--speakers N]
      [--chunk-ms 100] [--start S] [--duration D] [--no-realtime]  # stream only

Needs ffmpeg in PATH (for the audio length). On NixOS without uv/nix-ld it
also works without a venv, sherpa-onnx is not imported here:

  nix-shell -p "python3.withPackages(p: [p.numpy p.scipy p.requests])" ffmpeg \\
      --run "python scripts/server_eval.py ..."

The URL can also be set via ``STT_URL``.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ``requests`` is imported ONLY INSIDE THE FUNCTIONS that call it: the test venv
# does not have it (dev is pytest, httpx, hypothesis, mutmut —
# docs/architecture/testing.md) and should not get it. The tool runs for us via
# ``uv run --with requests``; only that way can a test import this module at all
# and exercise the seams without a server.

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sttich import audio, stream  # noqa: E402
from sttich.cli import _force_utf8_output  # noqa: E402
from diar_ref_eval import FRAME, _labels_at, _parse_reference  # noqa: E402
from tr_eval import _normalize, _read_reference, _wer  # noqa: E402


def _request_job(args: argparse.Namespace) -> tuple[dict, float]:
    """sttich server: create a job, poll until done, fetch the result JSON."""
    import requests

    data = {"language": args.language}
    if args.speakers:
        data["speakers"] = args.speakers
    t0 = time.perf_counter()
    with open(args.audio, "rb") as fh:
        r = requests.post(f"{args.url}/v1/jobs", files={"file": (Path(args.audio).name, fh)},
                          data=data, timeout=args.timeout)
    r.raise_for_status()
    job_id = r.json()["id"]
    while True:
        status = requests.get(f"{args.url}/v1/jobs/{job_id}", timeout=30).json()
        if status["status"] == "error":
            raise SystemExit(f"Job {job_id} failed: {status['error']}")
        if status["status"] == "done":
            break
        time.sleep(0.5)
    r = requests.get(f"{args.url}/v1/jobs/{job_id}/result", params={"format": "json"}, timeout=60)
    elapsed = time.perf_counter() - t0
    r.raise_for_status()
    return r.json(), elapsed


def _request(args: argparse.Namespace) -> tuple[dict, float]:
    """Sends the file to the server once; returns (JSON, seconds)."""
    import requests

    if args.mode == "job":
        return _request_job(args)
    with open(args.audio, "rb") as fh:
        files = {"file": (Path(args.audio).name, fh)}
        t0 = time.perf_counter()
        # The server accepts "model" only for OpenAI clients and ignores it.
        data = {"model": "whisper-1", "language": args.language,
                "response_format": "verbose_json"}
        r = requests.post(f"{args.url}/v1/audio/transcriptions", files=files, data=data,
                          timeout=args.timeout)
        elapsed = time.perf_counter() - t0
    r.raise_for_status()
    return r.json(), elapsed


def _diar_scores(segments: list[dict], reference: str, clip_len: float) -> None:
    """Speaker hit rates as in diar_ref_eval.py (Hungarian, 0.1 s frames)."""
    from scipy.optimize import linear_sum_assignment

    ref = _parse_reference(reference)
    ref_intervals = [(t, ref[i + 1][0] if i + 1 < len(ref) else clip_len, spk)
                     for i, (t, spk) in enumerate(ref)]
    true_speakers = sorted({spk for _, _, spk in ref_intervals})

    names = sorted({s["speaker"] for s in segments if s.get("speaker")})
    ids = {n: k for k, n in enumerate(names)}
    pred_intervals = [(s["start"], s["end"], ids[s["speaker"]]) for s in segments if s.get("speaker")]
    pred_clusters = sorted(ids.values())
    if not pred_clusters:
        print(">>> no speaker labels in the response")
        return

    frames = np.arange(0, clip_len, FRAME)
    ref_lab = _labels_at(frames, ref_intervals)
    pred_lab = _labels_at(frames, pred_intervals)
    valid = ref_lab >= 0
    n_valid = int(valid.sum())

    r_index = {r: i for i, r in enumerate(true_speakers)}
    conf = np.zeros((len(true_speakers), len(pred_clusters)), dtype=int)
    for rf, pf in zip(ref_lab[valid], pred_lab[valid]):
        if pf >= 0:
            conf[r_index[rf], pf] += 1
    rows, cols = linear_sum_assignment(-conf)
    matched = int(conf[rows, cols].sum())
    mapping = {pred_clusters[c]: true_speakers[r] for r, c in zip(rows, cols)}

    utt_ok = utt_total = 0
    for s, e, spk in ref_intervals:
        sel = (frames >= s) & (frames < e)
        clusters = pred_lab[sel]
        clusters = clusters[clusters >= 0]
        if not sel.any():
            continue
        utt_total += 1
        if clusters.size == 0:
            continue
        vals, counts = np.unique(clusters, return_counts=True)
        if mapping.get(int(vals[int(np.argmax(counts))])) == spk:
            utt_ok += 1

    acc = 100.0 * matched / n_valid if n_valid else 0.0
    utt_acc = 100.0 * utt_ok / utt_total if utt_total else 0.0
    count_ok = "OK" if len(pred_clusters) == len(true_speakers) else "MISMATCH"
    print(f">>> time-weighted hit rate: {acc:.1f}%  ({matched}/{n_valid} frames)")
    print(f">>> per-utterance hit rate: {utt_acc:.1f}%  ({utt_ok}/{utt_total} utterances)")
    print(f">>> speaker count: detected {len(pred_clusters)} vs. true {len(true_speakers)}  [{count_ok}]")


# --- Stream: PCM s16le in real-time pacing in ONE chunked body ----------------

def pcm_bytes(samples: np.ndarray) -> bytes:
    """float32 -> PCM s16le (16 kHz, mono), clipped to the int16 range.

    The inverse of ``stream.pcm_s16le_to_float32`` (contract
    docs/architecture/chunking.md: factor 32768) — bit-identical for all 65536
    int16 values, so the audio in the stream is numerically the same as in the
    file and the WER may be compared against the same reference values.

    The ``clip`` is mandatory and not decoration: without it the C cast flips
    1.0 to -32768 and 1.5 to -16384 (numpy 2.4.6, without any warning), and
    m4a/mp3 really do decode beyond 1.0. Nothing would turn red, only the WER
    would get worse.
    """
    scaled = np.rint(np.asarray(samples, dtype=np.float32) * stream.PCM_FULL_SCALE)
    clipped = np.clip(scaled, -stream.PCM_FULL_SCALE, stream.PCM_FULL_SCALE - 1)
    return clipped.astype("<i2").tobytes()


@dataclass
class StreamRun:
    """One run through /v1/audio/stream."""

    result: dict             # response JSON (verbose_json)
    wall_seconds: float      # first chunk to response
    stop_to_text: float      # last chunk to response, measured LOCALLY
    server_seconds: float | None   # processing_seconds from the response
    chunks: int
    bytes_sent: int


def stream_run(pcm: bytes, post, *, chunk_ms: int = 100, realtime: bool = True,
               sleep=time.sleep, clock=time.perf_counter) -> StreamRun:
    """Sends ``pcm`` in chunks of ``chunk_ms`` and measures stop to text.

    ``post(chunks)`` is the ONE seam: in production ``requests.post(...,
    data=<generator>)`` (generator = ``Transfer-Encoding: chunked``), in the
    test the TestClient or a stub. Expected is a response with
    ``raise_for_status()`` and ``json()``.

    Waiting is done against a target time, not with a fixed ``sleep`` per
    chunk: otherwise the compute time of each chunk adds up and 5 min of audio
    visibly take longer than 5 min. The ``body end`` mark is set by the
    generator itself, right after its last yield — that is where urllib3 has
    written the last chunk, only the 0 terminator is missing.
    """
    byte_rate = audio.TARGET_SAMPLE_RATE * stream.BYTES_PER_SAMPLE
    step = max(1, round(chunk_ms / 1000 * audio.TARGET_SAMPLE_RATE)) * stream.BYTES_PER_SAMPLE
    marks: dict = {}

    def chunks():
        for i in range(0, len(pcm), step):
            if realtime:
                remaining = t0 + i / byte_rate - clock()
                if remaining > 0:
                    sleep(remaining)
            marks["chunks"] = marks.get("chunks", 0) + 1
            yield pcm[i:i + step]
        marks["body_end"] = clock()

    t0 = clock()
    r = post(chunks())
    answered = clock()
    r.raise_for_status()          # 413/408/400 as errors, not as empty text
    result = r.json()
    return StreamRun(
        result=result,
        wall_seconds=answered - t0,
        stop_to_text=answered - marks.get("body_end", t0),
        server_seconds=result.get("processing_seconds"),
        chunks=marks.get("chunks", 0),
        bytes_sent=len(pcm),
    )


def stream_report(runs: list[StreamRun], clip_seconds: float) -> list[str]:
    """Report as lines; pure, does not print.

    Two numbers for the same thing, side by side and without a computed third:
    local (including the network path) and ``processing_seconds`` (measured on
    the server). Which one gets recorded is up to us. The real-time factor of
    the upload should be around ~1.0 — a clearly smaller one reveals a buffered
    body, and then all the compute time sits in ``stop to text`` without any
    test turning red.
    """
    lines = []
    for i, run in enumerate(runs, 1):
        server = "—" if run.server_seconds is None else f"{run.server_seconds:.2f}s"
        upload = run.wall_seconds - run.stop_to_text
        lines.append(
            f"[run {i}] stop to text local {run.stop_to_text:.2f}s · server {server}"
            f" · upload {upload:.1f}s = {upload / clip_seconds:.2f}x audio length"
            f" · {run.chunks} chunks, {run.bytes_sent} bytes")
    local = [r.stop_to_text for r in runs]
    lines.append(f">>> stop to text LOCAL best/median: {min(local):.2f}s /"
                 f" {statistics.median(local):.2f}s")
    server = [r.server_seconds for r in runs if r.server_seconds is not None]
    if server:
        lines.append(f">>> processing_seconds SERVER best/median: {min(server):.2f}s /"
                     f" {statistics.median(server):.2f}s")
    upload = [r.wall_seconds - r.stop_to_text for r in runs]
    lines.append(f">>> upload pacing: {statistics.median(upload) / clip_seconds:.2f}x"
                 f" of the audio length ({clip_seconds:.1f}s; expected ~1.00 — clearly"
                 " smaller means buffered instead of streamed)")
    for i, run in enumerate(runs, 1):
        duration = run.result.get("duration")
        if duration is not None and abs(duration - clip_seconds) > 0.05:
            lines.append(f"!!! run {i}: the server reports duration {duration:.2f}s instead"
                         f" of {clip_seconds:.2f}s — not everything arrived, missing"
                         " words are on this and not on the engine")
    return lines


def _stream_post(args: argparse.Namespace):
    """The seam in production: generator body = ``Transfer-Encoding: chunked``.

    ``data=<bytes>`` would be Content-Length and therefore buffered — the
    server would get everything at once and ``stop to text`` would contain the
    whole compute time.
    """
    import requests

    def post(chunks):
        return requests.post(
            f"{args.url}/v1/audio/stream",
            params={"language": args.language, "response_format": "verbose_json"},
            data=chunks, timeout=args.timeout)

    return post


def build_parser() -> argparse.ArgumentParser:
    """The CLI, split out of main() — so a test can check it without a run."""
    parser = argparse.ArgumentParser(description="Measure an STT server against a reference.")
    parser.add_argument("audio")
    parser.add_argument("reference", nargs="?")
    parser.add_argument("--mode", choices=["dictation", "job", "stream"], default="dictation")
    parser.add_argument("--language", default="de")
    parser.add_argument("--speakers", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=1,
                        help="runs (the 1st often includes model load time)")
    parser.add_argument("--url", default=os.environ.get("STT_URL", "http://127.0.0.1:9001"))
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--chunk-ms", type=int, default=100,
                        help="only --mode stream: chunk size of the body in milliseconds")
    parser.add_argument("--start", type=float, default=0.0,
                        help="only --mode stream: excerpt from second")
    parser.add_argument("--duration", type=float, default=None,
                        help="only --mode stream: length of the excerpt in seconds")
    parser.add_argument("--no-realtime", action="store_true",
                        help="only --mode stream: send without waiting (smoke test)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _force_utf8_output()

    sr = audio.TARGET_SAMPLE_RATE
    samples = audio.decode(args.audio)
    pcm = b""
    if args.mode == "stream":
        i0 = int(args.start * sr)
        i1 = len(samples) if args.duration is None else min(len(samples), i0 + int(args.duration * sr))
        samples = samples[i0:i1]
        pcm = pcm_bytes(samples)
    clip_len = len(samples) / sr
    del samples          # 1:52 h are ~430 MB float32; the bytes are what gets sent
    print(f"[audio] {Path(args.audio).name}  {clip_len:.1f}s  mode={args.mode}  "
          f"url={args.url}")

    result: dict = {}
    if args.mode == "stream":
        post = _stream_post(args)
        runs = [stream_run(pcm, post, chunk_ms=args.chunk_ms, realtime=not args.no_realtime)
                for _ in range(args.repeat)]
        for line in stream_report(runs, clip_len):
            print(line)
        result = runs[-1].result
    else:
        times = []
        for i in range(args.repeat):
            result, elapsed = _request(args)
            times.append(elapsed)
            print(f"[run {i + 1}] {elapsed:.2f}s  ({clip_len / elapsed:.1f}x realtime)")
        best = min(times)
        print(f"\n>>> wall time best/median: {best:.2f}s / {float(np.median(times)):.2f}s  "
              f"({clip_len / best:.1f}x realtime)")

    segments = result.get("segments") or []
    hyp_text = result["text"] if isinstance(result.get("text"), str) else " ".join(
        s.get("text", "") for s in segments)

    if args.reference:
        if args.mode == "stream" and (args.start or args.duration is not None):
            ref_text = _read_reference(args.reference, start=args.start,
                                       end=args.start + clip_len)
            print(f"[ref] excerpt {args.start:.0f}-{args.start + clip_len:.0f} s, "
                  "cut at whole utterances (edges imprecise)")
        else:
            ref_text = _read_reference(args.reference)
        ref_w = _normalize(ref_text)
        hyp_w = _normalize(hyp_text)
        wer, s, d, ins, n = _wer(ref_w, hyp_w)
        print(f">>> WER: {wer:.1f}%   (subst {s}, del {d}, ins {ins}; ref {n} / hyp {len(hyp_w)} words)")
        if args.mode == "job":
            _diar_scores(segments, args.reference, clip_len)
    else:
        print(f"\n{hyp_text.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
