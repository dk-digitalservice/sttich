"""sttich server: dictation and meetings over HTTP, one loaded model.

Two use cases, also at the same time:

- Dictation: ``POST /v1/audio/transcriptions`` (OpenAI-compatible, without
  speaker recognition). This is how the dictation client addresses the server.
- Meeting: ``POST /v1/jobs`` creates a job (transcription + diarization like
  the CLI), ``GET /v1/jobs/{id}`` returns status and progress,
  ``GET /v1/jobs/{id}/result`` the Markdown (or JSON).

The GPU is served by ``GPU_WORKERS`` worker threads from a
priority queue. Meetings run through in windows
(``FW_WINDOW_SECONDS``); a dictation gets in between two windows
instead of behind the whole meeting. Diarization computes in parallel on the CPU;
meeting jobs run one after another (``MEETING_JOBS_MAX``).

Jobs and results live only in memory (meeting content) and expire
after ``JOB_TTL_SECONDS`` or on restart. No auth: meant for a trusted LAN
or VPN.

  sttich-server [--host 0.0.0.0] [--port 9001] [--compute-type int8]
                [--threads 4] [--device auto|cuda|cpu]
                [--engine faster-whisper|parakeet]
                [--glossary-file PATH] [--candidates-file PATH]

``--device`` picks the device at startup (default ``auto``) and reaches
only the loader, never the decoding (docs/architecture/asr-engine.md, AE-1):
a GPU server needs no switch, a CPU-only machine passes ``cpu``
explicitly.

``--engine`` picks the engine at startup (default ``faster-whisper``). The choice is bound into ``Engine`` and
reaches exactly two places: WHICH loader runs and WHICH step
decodes. ``create_app`` does not know it (docs/architecture/server-api.md, "The
engine choice does not change the interface"); a client sees it only in
``/health`` (``model``, ``device``). ``--engine parakeet`` computes only on the
CPU and only with ``int8`` (asr-engine.md, "Second engine").

``--glossary-file`` stores proper names that are replaced in the
finished text after transcription; the query parameter ``glossary`` of the
three endpoints supplements the file. Without both, every response is the one
of today (glossary.md, server-api.md "Glossary").

``--candidates-file`` turns on the glossary collection box: six endpoints
under ``/v1/glossary`` (report, read, accept/reject, archive, replacements), likewise
without auth (candidates.md, server-api.md "Glossary maintenance").
"""

# Deliberately without ``from __future__ import annotations``: FastAPI evaluates
# the endpoint annotations, and the fastapi types are only imported in
# create_app (GpuQueue & Co. stay importable without the extra).

import argparse
import dataclasses
import itertools
import logging
import os
import queue
import tempfile
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import (__version__, audio, diarize, merge, models, output, stream)
from . import candidates as cand
from . import glossary as gloss
from . import guard
from . import transcribe as T

PRIO_DICTATION = 0
PRIO_MEETING = 1

# The selectable server engines, default first (asr-engine.md, "Second
# engine"). At the same time the ``choices`` of ``--engine``: a typo ends
# with code 2 instead of quietly landing somewhere.
ENGINES = ("faster-whisper", "parakeet", "moonshine")
# Engines that only compute on the CPU and whose int8 is in the weights.
CPU_ENGINES = ("parakeet", "moonshine")

JOB_TTL_SECONDS = 24 * 3600

# Limits of the stream (server-api.md, "Stream limits"): at most 30 min of audio
# per stream, and 30 s without data ends it. At module level so a test
# can set them small without the endpoint getting a parameter that
# operation never uses.
STREAM_MAX_AUDIO_SECONDS = 30 * 60
STREAM_IDLE_TIMEOUT_SECONDS = 30.0

# Two constants for concurrency (server-api.md, "Two constants
# for concurrency"): GPU_WORKERS is the number of worker threads of the
# GpuQueue, MEETING_JOBS_MAX the number of places in the job pool. Both are
# read at CONSTRUCTION in the SHELL as a module attribute, never bound as a
# default argument -- a default is evaluated at ``def`` time, and
# an assignment in a test would be ineffective. That is exactly the point of
# SA-5: the number is a SETTING, not a rule, and a test sets it itself
# like STREAM_MAX_AUDIO_SECONDS. Any other value than 1 is a new
# decision (a measurement, an amendment to server-api.md), never a quiet
# change; there is no start switch for it.
GPU_WORKERS = 1
MEETING_JOBS_MAX = 1


class GpuQueue:
    """``GPU_WORKERS`` worker threads for all GPU steps, lowest
    priority first."""

    def __init__(self) -> None:
        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        self._seq = itertools.count()
        for _ in range(GPU_WORKERS):
            threading.Thread(target=self._work, name="gpu", daemon=True).start()

    def submit(self, priority: int, fn: Callable[[], object]) -> Future:
        fut: Future = Future()
        self._queue.put((priority, next(self._seq), fn, fut))
        return fut

    def pending(self) -> int:
        return self._queue.qsize()

    def _work(self) -> None:
        while True:
            _prio, _seq, fn, fut = self._queue.get()
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn())
            except BaseException as exc:  # pass through to the caller
                fut.set_exception(exc)


@dataclass
class Job:
    id: str
    filename: str
    speakers: Optional[int]
    meeting_date: str
    prefix: str
    language: str
    status: str = "queued"  # queued | running | done | error
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    audio_seconds: Optional[float] = None
    asr: tuple[int, int] = (0, 0)
    diarization: tuple[int, int] = (0, 0)
    error: Optional[str] = None
    markdown: Optional[str] = None
    merged: list = field(default_factory=list)
    # The glossary travels with the job and never with the engine (server-api.md, "Glossary"):
    # ``_run_job`` is an engine method that only knows the job, and
    # ``create_app`` reads from the engine on exactly the seven points (SA-4).
    # ``glossary`` are the ENTRIES of the REQUEST, ``glossary_file`` is the
    # file glossary from ``create_app``; it is read only at job end.
    glossary: list = field(default_factory=list)
    glossary_file: Optional[gloss.FileGlossary] = None
    # Recorder of the replacements (``CandidateBox.record``) or ``None``.
    record: Optional[Callable[[str, str, int], None]] = None

    def public(self) -> dict:
        return {
            "id": self.id,
            "status": self.status,
            "filename": self.filename,
            "audio_seconds": self.audio_seconds,
            "progress": {
                "transcription": {"done": self.asr[0], "total": self.asr[1]},
                "diarization": {"done": self.diarization[0], "total": self.diarization[1]},
            },
            "created": _iso(self.created),
            "started": _iso(self.started),
            "finished": _iso(self.finished),
            "seconds": round(self.finished - self.started, 1)
            if self.started and self.finished else None,
            "error": self.error,
        }


def _iso(ts: Optional[float]) -> Optional[str]:
    """ISO-8601 with second resolution in UTC, suffix ``+00:00`` (SA-6).

    WHY the offset (server-api.md): the client that reads the status does not
    know the time zone of the server; a string without an offset will
    someday be read wrong. The MARKDOWN headline of the meeting document
    (``_run_job``, ``sttich/cli.py``) stays local time -- it is a
    document for people.
    """
    return (datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")
            if ts else None)


def _expire(jobs: dict[str, Job]) -> None:
    """The ONE home of the expiry rule (SA-6).

    Deletes every job whose CREATION is older than ``JOB_TTL_SECONDS``;
    the constant is read on EVERY call so a test can set it.
    Module level, not method: the read paths in ``create_app`` call it,
    and an ``engine._expire()`` would be the EIGHTH point on the engine
    object (SA-4 names exactly seven).
    """
    cutoff = time.time() - JOB_TTL_SECONDS
    for jid in [jid for jid, job in jobs.items() if job.created < cutoff]:
        del jobs[jid]


def _block_submitter(
    gpu, paths, pipeline, *, language: str, num_threads: int,
    transcribe_fn=T.transcribe_faster_whisper,
) -> Callable[[np.ndarray], Future]:
    """The seam to the GPU queue for a ``stream.StreamSession``.

    Enqueues a block with dictation priority and returns IMMEDIATELY (SS-4);
    it is computed in the GPU worker. Priority and decoding are bound by the
    caller, not the session (chunking.md): a block passes through
    ``transcribe_faster_whisper`` unchanged with ``window_seconds=None``, so in
    one pass and with the VAD of faster-whisper.

    ``transcribe_fn`` is a parameter so the harness can check the seam without
    a model and without a GPU.
    """
    def submit(samples: np.ndarray) -> Future:
        return gpu.submit(PRIO_DICTATION, lambda: transcribe_fn(
            samples, paths, language=language, num_threads=num_threads,
            pipeline=pipeline, window_seconds=None,
        ))

    return submit


class Engine:
    """Holds the model, the GPU queue, and the meeting jobs.

    The loader, the model paths, and the VAD factory are seams with the
    operation values as defaults (asr-engine.md, "The engine takes the
    loader and the model paths as parameters"): only so can a test without
    net, without model cache, and without a real VAD check what a start
    configuration reaches and what not. If ``paths`` are passed, the
    assembly from the cache drops out entirely.

    ``device`` reaches EXACTLY the loader and never the decode call (AE-1);
    ``self.device`` is instead the RESOLVED device from the pipeline -- what
    ``auto`` becomes, only CTranslate2 says. For Parakeet and Moonshine it
    is the constant ``cpu``: sherpa and the plain onnxruntime have no chain
    from which one could read it, and there is nothing else that ``auto``
    could quietly load.

    ``engine`` is the ONE place where the engine choice has effect
    (asr-engine.md, "Second engine"): it decides which loader runs, what
    ``model``/``device`` are called, and which step is bound into
    ``self.transcribe_fn``. Everything after that is the same object for all
    engines -- queue, session, chunker, endpoints, limits. ``self.pipeline``
    holds for Parakeet the RECOGNIZER, for Moonshine the ``MoonshineModel``;
    the name stays so that ``_block_submitter`` stays unchanged.
    """

    def __init__(self, compute_type: str = "int8", threads: int = 4,
                 device: str = "auto", *,
                 engine: str = "faster-whisper",
                 loader=T.load_faster_whisper,
                 recognizer_loader=T._build_recognizer,
                 moonshine_loader=T._build_moonshine,
                 paths: Optional[models.ModelPaths] = None,
                 vad_factory=stream.build_vad) -> None:
        # The three rejections stand BEFORE the assembly and before any loader:
        # otherwise a failed start first loads 640 MB and then aborts
        # (asr-engine.md, "Parakeet only computes on the CPU"). Checked
        # against != "int8" and not against a whitelist -- ``--compute-type``
        # deliberately has no choices, an "INT8" should not quietly pass.
        if engine not in ENGINES:
            raise ValueError(
                f"Unknown engine: {engine!r} (allowed: {', '.join(ENGINES)})")
        if engine in CPU_ENGINES and device == "cuda":
            raise ValueError(
                f"Engine {engine!r} only computes on the CPU: there is no "
                "--device cuda for it (asr-engine.md)")
        if engine in CPU_ENGINES and compute_type != "int8":
            raise ValueError(
                f"Engine {engine!r} only runs with --compute-type int8, not "
                f"{compute_type!r}: the int8 is baked into the weights")
        self.engine = engine
        self.threads = threads
        if paths is None:
            # VAD + speaker embedding, if not yet in the cache; Parakeet plus
            # its ONNX model (~640 MB from the sherpa releases).
            models.download([engine] if engine in CPU_ENGINES else [])
            paths = models.resolve_paths(engine=engine)
        self.paths = paths
        self._vad_factory = vad_factory
        if engine == "parakeet":
            self.pipeline = recognizer_loader(paths, num_threads=threads)
            self.model = T.PARAKEET_MODEL
            self.device = "cpu"
            self.transcribe_fn = T.transcribe_parakeet
        elif engine == "moonshine":
            self.pipeline = moonshine_loader(paths, num_threads=threads)
            self.model = T.MOONSHINE_MODEL
            self.device = "cpu"
            self.transcribe_fn = T.transcribe_moonshine
        else:
            self.pipeline = loader(compute_type=compute_type, num_threads=threads,
                                   device=device)
            self.model = T.FW_MODEL
            # Inner workings of faster-whisper 1.2.1 (already justified in
            # scripts/fw_eval.py), deliberately without a getattr fallback: an
            # "unknown" would satisfy the field list of SA-3, but not its
            # sentence. If the chain breaks on an upgrade, the START breaks and
            # not a test.
            self.device = self.pipeline.model.model.device
            self.transcribe_fn = T.transcribe_faster_whisper
        self.gpu = GpuQueue()
        self.jobs: dict[str, Job] = {}
        self._job_pool = ThreadPoolExecutor(
            max_workers=MEETING_JOBS_MAX, thread_name_prefix="job")
        if engine == "faster-whisper":
            # No warmup for Parakeet and Moonshine: both build their
            # ORT sessions in the constructor, there is no CUDA initialization
            # to catch up.
            self._warmup()

    def _warmup(self) -> None:
        """First GPU call initializes CUDA; not at the cost of the first dictation."""
        silence = np.zeros(audio.TARGET_SAMPLE_RATE, dtype=np.float32)
        gen, _ = self.pipeline.transcribe(
            silence, language="de", vad_filter=False, clip_timestamps=[{"start": 0.0, "end": 1.0}]
        )
        list(gen)

    def dictate(self, samples: np.ndarray, language: str) -> list[T.TranscriptSegment]:
        def _run(step):
            return self.gpu.submit(PRIO_DICTATION, step).result()

        return self.transcribe_fn(
            samples, self.paths, language=language, num_threads=self.threads,
            pipeline=self.pipeline, window_seconds=None, run=_run,
        )

    def transcribe_meeting(self, samples: np.ndarray, *, language: str = "de",
                           on_block=None) -> list[T.TranscriptSegment]:
        """The ASR part of a meeting job: windows of ``FW_WINDOW_SECONDS``,
        priority ``PRIO_MEETING``, one queue entry per window.

        Its own method and not built into ``_run_job`` so the window rule
        of AE-1 can be checked without ffmpeg and without diarization.
        """
        def _run(step):
            return self.gpu.submit(PRIO_MEETING, step).result()

        return self.transcribe_fn(
            samples, self.paths, language=language, num_threads=self.threads,
            pipeline=self.pipeline, on_block=on_block, run=_run,
        )

    def new_stream_session(self, language: str) -> stream.StreamSession:
        """One session per request: the sherpa VAD is stateful.

        Measured 12-31 ms (VAD) -- affordable, but CPU work, so the
        endpoint calls it in the thread pool. Only assembly; everything
        decidable stands in ``_block_submitter``.
        """
        return stream.StreamSession(
            stream.Chunker(self._vad_factory(self.paths.vad, self.threads)),
            _block_submitter(self.gpu, self.paths, self.pipeline,
                             language=language, num_threads=self.threads,
                             transcribe_fn=self.transcribe_fn),
        )

    def submit_job(self, job: Job, audio_path: Path) -> None:
        _expire(self.jobs)
        self.jobs[job.id] = job
        self._job_pool.submit(self._run_job, job, audio_path)

    def _run_job(self, job: Job, audio_path: Path) -> None:
        job.status, job.started = "running", time.time()
        try:
            samples = audio.decode(str(audio_path))
            job.audio_seconds = round(audio.duration_seconds(samples), 1)

            def _asr_progress(done: int, total: int) -> None:
                job.asr = (done, total)

            def _diar_progress(done: int, total: int) -> None:
                job.diarization = (done, total)

            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="diar") as pool:
                fut_diar = pool.submit(
                    diarize.diarize, samples, self.paths, num_speakers=job.speakers,
                    num_threads=self.threads, on_progress=_diar_progress,
                )
                transcript = self.transcribe_meeting(
                    samples, language=job.language, on_block=_asr_progress)
                speakers = fut_diar.result()

            merged = merge.assign_speakers(transcript, speakers)
            now = datetime.now().replace(microsecond=0)
            meta = {
                "created": now.isoformat(),
                "modified": job.meeting_date,
                "meeting_date": job.meeting_date,
                "audio_file": job.filename,
                "duration_min": int(round(job.audio_seconds / 60)),
                "speaker_count": merge.speaker_count(merged),
            }
            # Only HERE is the file read (glossary.md: "only at
            # replacement time") -- so a maintenance during a long meeting
            # still works. ``build_markdown`` gets the UNREPLACED list and
            # replaces itself per speaker turn; ``job.merged`` gets new
            # objects per segment (``log=False``, the journal lines are written
            # by the run over the turns).
            entries = gloss.merge(
                job.glossary,
                job.glossary_file.entries() if job.glossary_file else [])
            job.markdown = output.build_markdown(merged, meta, glossary=entries)
            job.merged = [
                dataclasses.replace(m, text=gloss.replace(m.text, entries,
                                                           log=False,
                                                           record=job.record))
                for m in merged
            ]
            job.status = "done"
        except Exception as exc:  # job errors belong in the status, not in the log alone
            job.status, job.error = "error", f"{type(exc).__name__}: {exc}"
        finally:
            job.finished = time.time()
            audio_path.unlink(missing_ok=True)


def _save_upload(upload) -> Path:
    """Writes an upload into a temp file (ffmpeg reads from the path)."""
    suffix = Path(upload.filename or "audio").suffix or ".bin"
    fd, name = tempfile.mkstemp(prefix="sttich-", suffix=suffix)
    with os.fdopen(fd, "wb") as fh:
        while chunk := upload.file.read(1 << 20):
            fh.write(chunk)
    return Path(name)


def create_app(engine: Engine, glossary: Optional[gloss.FileGlossary] = None,
               candidates: Optional[cand.CandidateBox] = None):
    import anyio
    from fastapi import (FastAPI, File, Form, HTTPException, Query, Request,
                         UploadFile)
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import JSONResponse, PlainTextResponse, Response
    from starlette.requests import ClientDisconnect

    app = FastAPI(title="sttich", version=__version__)
    # The query parameter of the three endpoints is also called ``glossary``;
    # under this name the FILE glossary stands here so both stay readable
    # side by side.
    file_glossary = glossary

    def _request_glossary(raw: Optional[str]) -> list:
        """The FIRST check of each of the three endpoints (SA-11).

        If the parameter is missing or empty, that is no error (empty
        request glossary); broken is 400 with ``glossary: <message>``, before
        decoding, before a session is built or a job is created.
        """
        try:
            return gloss.parse_param(raw or "")
        except gloss.GlossaryError as exc:
            raise HTTPException(status_code=400,
                                detail=f"glossary: {exc}") from exc

    def _require_format(response_format: str) -> None:
        if response_format not in ("json", "text", "verbose_json"):
            raise HTTPException(
                status_code=400,
                detail=f"response_format {response_format!r} not supported")

    def _dictation_response(segments, *, language: str, response_format: str,
                            duration: float, processing_seconds: float,
                            glossary_entries=()):
        """The dictation response -- ONE place for file and stream.

        Both endpoints give the same: ``json``, ``text``, ``verbose_json``,
        otherwise 400. Only where ``duration`` and ``processing_seconds``
        come from, the caller knows (stream: audio length of the body, body
        end to response).

        Here -- and only here -- is replaced for dictation and stream
        (server-api.md, "Replacement points"): the entries of the request
        united with those of the file, ONCE over the whole text and in
        ``verbose_json`` additionally per segment with ``log=False``. The
        file is read for the first time there. Without entries both are the
        identity (GL-1), so no second path is needed.
        """
        _require_format(response_format)
        entries = gloss.merge(
            list(glossary_entries),
            file_glossary.entries() if file_glossary else [])
        text = gloss.replace(" ".join(s.text for s in segments).strip(),
                               entries,
                               record=candidates.record if candidates else None)
        if response_format == "text":
            return PlainTextResponse(text)
        if response_format == "verbose_json":
            return {
                "task": "transcribe",
                "language": language,
                "duration": round(duration, 2),
                "text": text,
                "segments": [
                    {"id": i, "start": round(s.start, 2), "end": round(s.end, 2),
                     "text": gloss.replace(s.text, entries, log=False)}
                    for i, s in enumerate(segments)
                ],
                "processing_seconds": round(processing_seconds, 2),
            }
        return {"text": text}

    @app.get("/health")
    def health() -> dict:
        running = [j.id for j in engine.jobs.values() if j.status in ("queued", "running")]
        return {
            "status": "ok",
            "model": engine.model,
            "device": engine.device,
            "gpu_queue": engine.gpu.pending(),
            "jobs_active": len(running),
        }

    @app.post("/v1/audio/transcriptions", responses={
        400: {"description": "unknown response_format, broken glossary parameter "
                             "or undecodable audio"},
    })
    def transcriptions(
        file: UploadFile = File(...),
        model: str = Form("whisper-1"),
        language: str = Form("de"),
        response_format: str = Form("json"),
        prompt: Optional[str] = Form(None),
        temperature: Optional[float] = Form(None),
        glossary: Optional[str] = Query(None),
    ):
        # First the glossary: an error that the client fixes in a second
        # should cost no temp file and no compute time (SA-11).
        entries = _request_glossary(glossary)
        # model/prompt/temperature the server takes in so OpenAI clients
        # do not fail; there is only one model with fixed settings.
        del model, prompt, temperature
        path = _save_upload(file)
        try:
            t0 = time.perf_counter()
            samples = audio.decode(str(path))
            segments = engine.dictate(samples, language)
            elapsed = time.perf_counter() - t0
        except audio.AudioError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            path.unlink(missing_ok=True)

        return _dictation_response(
            segments, language=language, response_format=response_format,
            duration=audio.duration_seconds(samples), processing_seconds=elapsed,
            glossary_entries=entries,
        )

    @app.post("/v1/audio/stream", responses={
        400: {"description": "unknown response_format, broken glossary parameter "
                             "or the body ends in the middle of a sample"},
        408: {"description": "no data for STREAM_IDLE_TIMEOUT_SECONDS"},
        413: {"description": "more than STREAM_MAX_AUDIO_SECONDS of audio, also when already announced by Content-Length"},
        499: {"description": "connection dropped during the body (the response is not delivered)"},
    })
    async def stream_audio(request: Request, language: str = "de",
                           response_format: str = "json",
                           glossary: Optional[str] = Query(None)):
        """Dictation as stream: blocks compute WHILE the body is still running.

        ``async def`` is a must because ``request.stream()`` is asynchronous
        -- and so the handler itself carries the load of keeping the
        event loop free. That is why a ``run_in_threadpool`` stands behind
        every piece: building the session (VAD, 12-31 ms), ``feed``
        (0.55 ms per 100-ms piece) and ``finish`` (waits for the futures)
        are CPU work and would otherwise block every other request.

        If ``Content-Length`` already announces more than
        ``STREAM_MAX_AUDIO_SECONDS`` of audio, the endpoint answers 413
        before a session comes into existence. The limits (server-api.md,
        "Stream limits") are ONE bracket around exactly this flow: more than
        ``STREAM_MAX_AUDIO_SECONDS`` of audio -> 413, no piece for
        ``STREAM_IDLE_TIMEOUT_SECONDS`` -> 408 (also before the first), a
        half sample at the body end -> 400, a connection drop -> 499. In
        each of these cases ``session.abort()`` and ``finish()`` do NOT run:
        the not-yet-started blocks leave the queue (SS-3). The time limit
        only measures the WAIT for the next piece -- that is why the manual
        operation instead of ``async for``; a smooth ``async for`` loses it
        or shifts it around ``feed()``.
        """
        # The glossary stands BEFORE everything else: before the format
        # check, before the Content-Length check and before a session comes
        # into existence (SA-11).
        entries = _request_glossary(glossary)
        _require_format(response_format)  # 400, before reading or computing
        # If the header already announces more than the limit allows: 413
        # immediately, without session. A chunked body has no header and runs
        # as before into the limit in the body.
        length = request.headers.get("content-length")
        limit = STREAM_MAX_AUDIO_SECONDS * audio.TARGET_SAMPLE_RATE * stream.BYTES_PER_SAMPLE
        if length is not None and int(length) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"more than {STREAM_MAX_AUDIO_SECONDS} s of audio in the stream")
        session = await run_in_threadpool(engine.new_stream_session, language)
        try:
            stream_iter = request.stream().__aiter__()
            while True:
                try:
                    with anyio.fail_after(STREAM_IDLE_TIMEOUT_SECONDS):
                        chunk = await stream_iter.__anext__()
                except StopAsyncIteration:
                    break
                if chunk:  # the last b'' is only the end mark
                    await run_in_threadpool(session.feed, chunk)
                    if session.audio_seconds > STREAM_MAX_AUDIO_SECONDS:
                        raise HTTPException(
                            status_code=413,
                            detail=f"more than {STREAM_MAX_AUDIO_SECONDS} s of audio in the stream")
            if session.bytes_fed % stream.BYTES_PER_SAMPLE:
                raise HTTPException(
                    status_code=400, detail="the body ends in the middle of a sample")
            t0 = time.perf_counter()
            segments = await run_in_threadpool(session.finish)
        except BaseException as exc:
            # EXACTLY ONE bracket, and abort() as FIRST, without case
            # distinction: a later, narrower path set next to it would
            # otherwise quietly skip the abort and the blocks would keep
            # running through the GPU. Directly and not via
            # run_in_threadpool -- abort() only tells futures to cancel, and
            # an error path that first needs a thread is one too many. What
            # the client gets is decided only afterwards.
            session.abort()
            if isinstance(exc, TimeoutError):  # anyio.fail_after
                raise HTTPException(
                    status_code=408,
                    detail=f"no data for {STREAM_IDLE_TIMEOUT_SECONDS} s") from exc
            if isinstance(exc, ClientDisconnect):
                # 499 (nginx convention) instead of re-raising: uvicorn
                # returns quietly in send after a disconnect (h11_impl.py:459),
                # the response is therefore consequenceless -- a raise would
                # stand there instead as "Exception in ASGI application" in
                # the log.
                return Response(status_code=499)
            raise
        # The stopwatch stands BEFORE the response formatting: the replacement
        # does not belong into ``processing_seconds`` (server-api.md, decision
        # 2026-10-05). And it is CPU work, so it goes over the thread pool
        # like ``feed`` and ``finish`` -- the loop stays free.
        elapsed = time.perf_counter() - t0
        return await run_in_threadpool(
            _dictation_response,
            segments, language=language, response_format=response_format,
            duration=session.audio_seconds,
            processing_seconds=elapsed,
            glossary_entries=entries,
        )

    @app.post("/v1/jobs", status_code=202, responses={
        400: {"description": "broken date or broken glossary parameter"},
    })
    def create_job(
        file: UploadFile = File(...),
        speakers: Optional[int] = Form(None),
        date: Optional[str] = Form(None),
        prefix: str = Form(""),
        language: str = Form("de"),
        glossary: Optional[str] = Query(None),
    ) -> dict:
        # First the glossary -- before the date check and before a job
        # comes into existence (SA-11). The file is read only at job end.
        entries = _request_glossary(glossary)
        filename = Path(file.filename or "audio").name
        try:
            meeting_date = output.derive_date(filename, date).isoformat()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"date: {exc}") from exc
        job = Job(id=uuid.uuid4().hex[:12], filename=filename, speakers=speakers,
                  meeting_date=meeting_date, prefix=prefix, language=language,
                  glossary=entries, glossary_file=file_glossary,
                  record=candidates.record if candidates else None)
        engine.submit_job(job, _save_upload(file))
        return job.public()

    def _job(job_id: str) -> Job:
        _expire(engine.jobs)
        job = engine.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job unknown or expired")
        return job

    @app.get("/v1/jobs")
    def list_jobs() -> list[dict]:
        _expire(engine.jobs)
        return [j.public() for j in sorted(engine.jobs.values(), key=lambda j: j.created)]

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        return _job(job_id).public()

    @app.get("/v1/jobs/{job_id}/result")
    def get_result(job_id: str, format: str = "md"):
        job = _job(job_id)
        if job.status != "done":
            return JSONResponse(job.public(), status_code=409)
        if format == "json":
            return {
                **job.public(),
                "segments": [
                    {"start": round(m.start, 2), "end": round(m.end, 2),
                     "speaker": m.speaker_label, "text": m.text}
                    for m in job.merged
                ],
            }
        stem = f"{job.prefix}{Path(job.filename).stem}"
        return PlainTextResponse(
            job.markdown, media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}.md"'},
        )

    @app.delete("/v1/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str) -> None:
        job = _job(job_id)
        if job.status in ("queued", "running"):
            raise HTTPException(status_code=409, detail="job still running")
        del engine.jobs[job_id]

    # Glossary maintenance (server-api.md, "Glossary maintenance"): six
    # endpoints, always registered, without auth. Order at each: switch ->
    # body. None reads the engine, none goes over the GPU queue.
    box = candidates

    def _box_or_404() -> cand.CandidateBox:
        if box is None:
            raise HTTPException(
                status_code=404,
                detail="no candidate box: server started without --candidates-file")
        return box

    async def _box_call(work, request: Request):
        """Read the body, then the check, the glossary match, and the file
        access as a whole in the thread pool; the exceptions become
        400/409/500 HERE."""
        body = await request.body()
        try:
            return await run_in_threadpool(work, body)
        except cand.CandidateError as exc:
            raise HTTPException(status_code=400,
                                detail=f"candidates: {exc}") from exc
        except cand.Conflict as exc:
            raise HTTPException(status_code=409,
                                detail=f"candidates: {exc}") from exc
        except OSError as exc:
            raise HTTPException(status_code=500,
                                detail=f"candidates: {exc}") from exc

    no_box = {404: {"description": "server started without --candidates-file"}}
    broken = {400: {"description": "broken request (candidates: <message>)"}}
    write_error = {500: {"description": "write error (candidates: <message>)"}}

    @app.get("/v1/glossary", responses={
        404: {"description": "server started without --glossary-file"},
    })
    def get_glossary():
        if file_glossary is None:
            raise HTTPException(
                status_code=404,
                detail="no file glossary: server started without --glossary-file")
        return [{"name": e.name, "variants": list(e.variants),
                 "literal": list(e.literal), "line": e.line}
                for e in file_glossary.entries()]

    @app.get("/v1/glossary/candidates", responses=no_box)
    def get_candidates():
        return [dataclasses.asdict(m) for m in _box_or_404().pending()]

    @app.post("/v1/glossary/candidates",
              responses={**broken, **no_box, **write_error})
    async def post_candidates(request: Request):
        k = _box_or_404()

        def report(body: bytes):
            host, reported = cand.check_report(body)
            return k.report(host, reported,
                            file_glossary.entries() if file_glossary else [])

        return await _box_call(report, request)

    @app.post("/v1/glossary/candidates/decide", responses={
        **broken, **no_box,
        409: {"description": "the state of the glossary does not allow the entry "
                             "(candidates: <message>)"},
        **write_error,
    })
    async def decide_candidates(request: Request):
        k = _box_or_404()
        return await _box_call(
            lambda body: k.decide(cand.check_decision(body)),
            request)

    @app.get("/v1/glossary/candidates/archive", responses=no_box)
    def get_archive():
        return _box_or_404().archive()

    @app.get("/v1/glossary/replacements", responses=no_box)
    def get_replacements():
        return _box_or_404().replacements(
            file_glossary.entries() if file_glossary else [])

    return app


def _build_parser() -> argparse.ArgumentParser:
    """The CLI form as its own function (pattern ``sttich/cli.py``) so a
    test can check it without a process start."""
    parser = argparse.ArgumentParser(prog="sttich-server", description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--threads", type=int, default=4,
                        help="CPU threads for model, VAD, and diarization")
    # choices so a typo (--device gpu) ends with code 2 instead of quietly
    # going to CTranslate2 (asr-engine.md, "Device and deployment").
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                        help="Device for the loader (default auto)")
    parser.add_argument("--engine", choices=ENGINES, default=ENGINES[0],
                        help="Engine for the loader and the decode step "
                             "(default faster-whisper)")
    parser.add_argument("--glossary-file", default=None,
                        help="Glossary file for the proper-name replacement "
                             "(without the switch no file glossary)")
    parser.add_argument("--candidates-file", default=None,
                        help="Candidates file for the glossary maintenance "
                             "(without the switch no candidate endpoints)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # BEFORE uvicorn.run, otherwise no INFO line of the logger
    # ``sttich.glossary`` reaches the journal: Python gives without
    # configuration only WARNING and higher out, and uvicorn configures
    # only its own loggers (server-api.md, "Logging").
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import uvicorn

    engine = Engine(args.compute_type, args.threads, args.device,
                    engine=args.engine)
    # As keywords EXACTLY the given switches, at most ONE extra argument --
    # never a written-out ``None``: tests replace ``create_app`` with a
    # one-argument fake, some with a two-argument one (server-api.md,
    # "Glossary maintenance").
    kw = {}
    if args.candidates_file:
        kw["candidates"] = cand.CandidateBox(
            args.candidates_file, glossary_path=args.glossary_file or None,
            guard=guard.check)
    if args.glossary_file:
        kw["glossary"] = gloss.FileGlossary(args.glossary_file)
    app = create_app(engine, **kw)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
