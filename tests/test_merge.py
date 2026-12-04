"""Tests for speaker assignment and labeling in the merge.

sherpa provides 0-based speaker indices; externally they should appear as
1-based labels with a hyphen (``Sprecher-1``, ``Sprecher-2``).
"""

from sttich.diarize import SpeakerSegment
from sttich.merge import assign_speakers, speaker_count
from sttich.transcribe import TranscriptSegment


def test_zero_based_index_becomes_one_based_label():
    transcript = [TranscriptSegment(start=0.0, end=2.0, text="Hallo")]
    speakers = [SpeakerSegment(start=0.0, end=2.0, speaker=0)]
    merged = assign_speakers(transcript, speakers)
    assert merged[0].speaker == 0          # raw index stays 0-based
    assert merged[0].speaker_label == "Sprecher-1"


def test_higher_index_label_uses_hyphen_and_offset():
    transcript = [TranscriptSegment(start=10.0, end=12.0, text="Text")]
    speakers = [SpeakerSegment(start=10.0, end=12.0, speaker=2)]
    merged = assign_speakers(transcript, speakers)
    assert merged[0].speaker_label == "Sprecher-3"


def test_no_speakers_falls_back_to_first_label():
    transcript = [TranscriptSegment(start=0.0, end=1.0, text="Solo")]
    merged = assign_speakers(transcript, [])
    assert merged[0].speaker == 0
    assert merged[0].speaker_label == "Sprecher-1"


def test_assigns_by_largest_overlap():
    transcript = [TranscriptSegment(start=0.0, end=4.0, text="x")]
    speakers = [
        SpeakerSegment(start=0.0, end=1.0, speaker=0),   # 1s Overlap
        SpeakerSegment(start=1.0, end=4.0, speaker=1),   # 3s overlap -> wins
    ]
    merged = assign_speakers(transcript, speakers)
    assert merged[0].speaker == 1
    assert merged[0].speaker_label == "Sprecher-2"


def test_speaker_count_distinct():
    transcript = [
        TranscriptSegment(start=0.0, end=1.0, text="a"),
        TranscriptSegment(start=2.0, end=3.0, text="b"),
    ]
    speakers = [
        SpeakerSegment(start=0.0, end=1.0, speaker=0),
        SpeakerSegment(start=2.0, end=3.0, speaker=1),
    ]
    merged = assign_speakers(transcript, speakers)
    assert speaker_count(merged) == 2
