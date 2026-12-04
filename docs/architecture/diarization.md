# Diarization

Who spoke when. Implemented in `sttich/diarize.py`; the transcript is assigned
to speakers in `sttich/merge.py`.

## Method

- **Own pipeline on the CPU, built on sherpa-onnx:** Silero VAD → 2 s windows
  with a 1 s hop → one TitaNet-Small embedding per window → NME-SC estimates the
  number of speakers (p up to 40, at most 10 speakers) → spectral clustering →
  windows merged into segments.
- **No pyannote.** Why: on the 5-minute test recording, pyannote community-1
  (as used in WhisperX) attributed 64 % of the utterances correctly, sttich
  88.7 % (both measured on the output segments).
- **The speaker count is estimated; `speakers` is optional.** On the long
  meeting recording (3 speakers) the estimate was right on its own; passing
  `speakers=3` gave an identical result.

## Numerics for long recordings

- **Sparse affinity (top-p neighbours); eigenvalues via the normalized
  adjacency S = D^-1/2 A D^-1/2 with ARPACK `LA`** (eig(L) = 1 − eig(S)). If the
  graph has at least m+1 connected components, all requested eigenvalues are 0
  and ARPACK is skipped; if ARPACK fails anyway, the dense path is used.
- Why: the dense Laplacian with ARPACK `SA` aborted on a 90-minute recording
  after 19 minutes with `ArpackNoConvergence`. Now NME takes 0.5 s and
  clustering 0.2 s; on the 5-minute recording the segments are bit-identical to
  the old path.
- The same numerics apply to the CLI and the server.

## Place in the flow

- Runs in parallel to transcription (CLI `--parallel`, server meeting job), in
  its own threads.
- **Global, not streamable:** clustering needs the whole recording. That is why
  meetings run as jobs, and an audio stream (dictation) has no diarization.
- Transcript → speaker: the speaker with the largest overlap in time wins.

## Reference measurements

| Recording | Utterances correct | Speaker count |
|---|---|---|
| 5-minute recording, diarization windows (`scripts/diar_ref_eval.py`) | 94.3 % | 4 of 4 |
| 5-minute recording, output segments (`scripts/server_eval.py --mode job`) | 88.7 % | 4 of 4 |
| Long meeting, 1:52 h, output segments | 87.9 % | 3 of 3 |

The two kinds of measurement are not interchangeable; always compare like with
like.
