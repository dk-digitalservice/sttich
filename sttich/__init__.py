"""sttich — local meeting transcription with speaker diarization.

Offline pipeline based on sherpa-onnx:
Audio → ffmpeg (16 kHz Mono float32) → ASR (Parakeet TDT v3, VAD-Chunking)
→ Diarization → Timestamp merge → Markdown.
"""

__version__ = "0.1.0"
