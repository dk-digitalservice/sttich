"""Timestamp alignment of transcript segments and speaker windows.

Greedy alignment: each transcript segment is assigned the speaker whose
diarization window has the largest temporal overlap with the segment. If no
window overlaps, the temporally nearest speaker is chosen.
"""

from __future__ import annotations

from dataclasses import dataclass

from .diarize import SpeakerSegment
from .transcribe import TranscriptSegment


@dataclass
class MergedSegment:
    """Transcript segment with an assigned speaker label."""

    start: float
    end: float
    speaker: int
    speaker_label: str
    text: str


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Length of the overlap of two intervals (0 if disjoint)."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _best_speaker(
    seg: TranscriptSegment, speakers: list[SpeakerSegment]
) -> int:
    """Finds the speaker with the largest overlap; fallback: nearest window."""
    best_overlap = 0.0
    best_speaker = -1
    for sp in speakers:
        ov = _overlap(seg.start, seg.end, sp.start, sp.end)
        if ov > best_overlap:
            best_overlap = ov
            best_speaker = sp.speaker

    if best_speaker != -1:
        return best_speaker

    # No overlap -> temporally nearest window (distance to the segment midpoint).
    mid = (seg.start + seg.end) / 2.0
    nearest = -1
    nearest_dist = float("inf")
    for sp in speakers:
        if sp.start <= mid <= sp.end:
            dist = 0.0
        else:
            dist = min(abs(sp.start - mid), abs(sp.end - mid))
        if dist < nearest_dist:
            nearest_dist = dist
            nearest = sp.speaker
    return nearest


def assign_speakers(
    transcript: list[TranscriptSegment],
    speakers: list[SpeakerSegment],
) -> list[MergedSegment]:
    """Assigns a speaker to every transcript segment (greedy by overlap)."""
    merged: list[MergedSegment] = []
    for seg in transcript:
        speaker = _best_speaker(seg, speakers) if speakers else 0
        if speaker < 0:
            speaker = 0
        merged.append(
            MergedSegment(
                start=seg.start,
                end=seg.end,
                speaker=speaker,
                # sherpa index is 0-based; externally 1-based with a hyphen.
                speaker_label=f"Sprecher-{speaker + 1}",
                text=seg.text,
            )
        )
    return merged


def speaker_count(merged: list[MergedSegment]) -> int:
    """Number of distinct speakers in the result."""
    return len({m.speaker for m in merged})
