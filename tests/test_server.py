"""Tests for the sttich server: GPU queue and HTTP interface.

The API tests run against a fake instead of the real model; they need
the ``server`` extra and ffmpeg (audio decoding as in operation).
"""

import io
import shutil
import threading
import wave

import numpy as np
import pytest

from sttich.server import PRIO_DICTATION, PRIO_MEETING, GpuQueue
from sttich.transcribe import TranscriptSegment


def test_gpu_queue_prefers_dictation_over_waiting_meeting_steps():
    gpu = GpuQueue()
    gate = threading.Event()
    order: list[str] = []
    blocker = gpu.submit(PRIO_MEETING, gate.wait)  # occupies the worker
    later = [
        gpu.submit(PRIO_MEETING, lambda: order.append("meeting-1")),
        gpu.submit(PRIO_MEETING, lambda: order.append("meeting-2")),
        gpu.submit(PRIO_DICTATION, lambda: order.append("dictation")),
    ]
    gate.set()
    blocker.result(timeout=5)
    for fut in later:
        fut.result(timeout=5)
    assert order == ["dictation", "meeting-1", "meeting-2"]


def test_gpu_queue_passes_exceptions_to_caller():
    gpu = GpuQueue()

    def boom():
        raise RuntimeError("broken")

    with pytest.raises(RuntimeError, match="broken"):
        gpu.submit(PRIO_DICTATION, boom).result(timeout=5)


# --- HTTP ---------------------------------------------------------------------

class FakeEngine:
    device = "cpu"

    def __init__(self):
        self.jobs = {}
        self.gpu = GpuQueue()

    def dictate(self, samples, language):
        assert samples.dtype == np.float32 and len(samples) > 0
        return [TranscriptSegment(0.0, 1.0, "Hallo"), TranscriptSegment(1.2, 2.0, "Welt.")]


def _wav_bytes(seconds: float = 2.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(int(16000 * seconds), dtype=np.int16).tobytes())
    return buf.getvalue()


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not found")
    from fastapi.testclient import TestClient

    from sttich.server import create_app

    return TestClient(create_app(FakeEngine()))


def test_transcriptions_json(client):
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", _wav_bytes())},
                    data={"model": "whisper-1"})
    assert r.status_code == 200
    assert r.json() == {"text": "Hallo Welt."}


def test_transcriptions_text_and_verbose(client):
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", _wav_bytes())},
                    data={"response_format": "text"})
    assert r.text == "Hallo Welt."
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", _wav_bytes())},
                    data={"response_format": "verbose_json"})
    body = r.json()
    assert body["duration"] == pytest.approx(2.0)
    assert [s["text"] for s in body["segments"]] == ["Hallo", "Welt."]


def test_transcriptions_rejects_non_audio(client):
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"kein audio")})
    assert r.status_code == 400


def test_unknown_job_is_404(client):
    assert client.get("/v1/jobs/gibtsnicht").status_code == 404
