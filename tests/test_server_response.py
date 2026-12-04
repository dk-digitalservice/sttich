# why: SA-7
"""Pin for the dictation response in sttich/server.py (server-api.md, SA-7).

A state predicate against a WRITTEN-OUT expectation -- explicitly NOT a
differential. SA-1 and SA-8 already carry the differential, and it is blind at
exactly this spot: both dictation endpoints format at EXACTLY ONE place
(``_dictation_response``, server-api.md), so any mutation there changes BOTH
responses equally and is not noticed when comparing the two endpoints
(testing.md, "a DIFFERENTIAL oracle over two callers of ONE shared function
only proves that they share it"; measured: 27 surviving mutants in that
function). That is why every field name here stands as a LITERAL, every status
code as a LITERAL and every number against an expectation computed in the
test.

What is pinned, for BOTH endpoints -- ``POST /v1/audio/transcriptions`` and
``POST /v1/audio/stream``:

- ``verbose_json`` has EXACTLY ``task``, ``language``, ``duration``, ``text``,
  ``segments``, ``processing_seconds``; ``task`` is literally
  ``"transcribe"``; every segment has EXACTLY ``id``, ``start``, ``end``,
  ``text`` with ``id`` as a running number FROM 0; every time value is
  ``round(x, 2)``.
- ``json`` has EXACTLY ``text``; ``text`` is ``text/plain`` with
  ``" ".join(s.text for s in segments).strip()``.
- Every ``response_format`` outside ``{json, text, verbose_json}`` is EXACTLY
  400 -- including ``"JSON"``, ``"Text"``, ``"verbose_JSON"``.

The generators cross: endpoint (file, stream) x segment list (count, times,
text down to the empty segment, down to the empty list) x segment times with
MORE than two decimal places (without this axis the rounding to 2 is not
observable, SA-7) x audio length, likewise with more than two decimal places
x language x ``response_format`` (the three valid ones, the three deviating
only in upper/lower case, and arbitrary others).

BOUNDARY, measured 2026-10-02 (and already 2026-09-27 in chunk 03-08): the
EMPTY ``response_format`` is observable only on the STREAM. An empty multipart
field does not reach the file endpoint as ``""``; it answers with its default
``json`` and 200 -- that is a difference of the two TRANSPORTS, not of the two
responses, and a test demanding 400 there could never go green without
changing the transport. The empty value is therefore an axis of the stream and
none of the file endpoint.

Driven through the FastAPI ``TestClient`` in-process, with a stub instead of
a model and never against port 9001 (testing.md, "Test-Hygiene"). ffmpeg does
not run: ``server.audio.decode`` is the seam that spares the file endpoint
decoding.

Umlauts are written as ae/oe/ue, as in the rest of the test suite.
"""

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from sttich import audio, server
from sttich import transcribe as T

pytest.importorskip("fastapi")   # Extra "server"
pytest.importorskip("httpx")     # Dependency group "dev"

SR = audio.TARGET_SAMPLE_RATE

# The formats, literally from server-api.md.
FORMATS = ("json", "text", "verbose_json")

# The fields of the verbose_json response and of a segment, as LITERALS from
# server-api.md / SA-7 -- never read from _dictation_response.
VERBOSE_FIELDS = frozenset({"task", "language", "duration", "text", "segments",
                            "processing_seconds"})
SEGMENT_FIELDS = frozenset({"id", "start", "end", "text"})

LANGUAGES = ("de", "en", "fr", "nl", "zh")

# Formats differing only in upper/lower case: the axis SA-7 names explicitly.
CASE_VARIANTS = ("JSON", "Text", "verbose_JSON", "VERBOSE_JSON", "Json",
                 "TEXT")


# --- Tooling ----------------------------------------------------------------

@contextlib.contextmanager
def _patched(target, name, value):
    """``setattr`` with rollback.

    Not pytest's ``monkeypatch``: that is function-scoped and does not get on
    with ``@given`` (HealthCheck.function_scoped_fixture).
    """
    old = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, old)


class _Switch:
    """A pointer to the engine of the example.

    ``create_app`` binds the engine once; so that not every example builds its
    own app and its own TestClient (the build costs more than the request),
    the app sees this switch and every example flips it.
    """

    def __init__(self):
        self.target = None

    def __getattr__(self, name):
        return getattr(self.target, name)


_SWITCH = _Switch()
_BUILT = []


def _client(engine):
    """TestClient via ``create_app`` -- in-process, a stub instead of a model,
    never against port 9001 (testing.md)."""
    _SWITCH.target = engine
    if not _BUILT:
        from fastapi.testclient import TestClient
        _BUILT.append(TestClient(server.create_app(_SWITCH)))
    return _BUILT[0]


# --- Stubs ------------------------------------------------------------------

class _EngineStub:
    """EXACTLY the seven points ``create_app`` uses (SA-4). Every EIGHTH
    access is an error."""

    model = "stub"
    device = "cpu"

    def __init__(self, segments=(), session=None):
        self.jobs = {}
        self.gpu = SimpleNamespace(pending=lambda: 0)
        self._segments = list(segments)
        self._session = session
        self.dictations = []
        self.sessions = []

    def dictate(self, samples, language):
        self.dictations.append((len(samples), language))
        return list(self._segments)

    def new_stream_session(self, language):
        self.sessions.append(language)
        assert self._session is not None, "this test wanted no session"
        return self._session

    def submit_job(self, job, audio_path):
        raise AssertionError("this test creates no meeting jobs")

    def __getattr__(self, name):
        raise AssertionError(
            f"create_app used an EIGHTH point of the engine: {name!r} "
            "-- SA-4 names exactly seven")


class _SessionStub:
    """The five points the stream endpoint uses from the session.

    ``audio_seconds`` is GIVEN (the audio length of the body, server-api.md)
    and not derived from the endpoint -- otherwise the test would check its
    own arithmetic.
    """

    def __init__(self, segments, audio_seconds):
        self._segments = list(segments)
        self.audio_seconds = float(audio_seconds)
        self.bytes_fed = 0
        self.finished = 0
        self.aborts = 0

    def feed(self, data):
        self.bytes_fed += len(data)

    def finish(self):
        self.finished += 1
        return list(self._segments)

    def abort(self):
        self.aborts += 1


# --- Generators -------------------------------------------------------------

# Times with GUARANTEED three decimal places (n never divisible by 10):
# without them the rounding to 2 would not be observable (SA-7, generator
# axis).
three_places = (st.integers(1, 3_600_000).filter(lambda n: n % 10)
                .map(lambda n: n / 1000))
times = three_places | st.floats(0.0, 3600.0, allow_nan=False,
                                 allow_infinity=False)
texts = st.text(alphabet=st.characters(exclude_categories=("Cs",)), max_size=20)
segment_lists = st.lists(
    st.builds(T.TranscriptSegment, start=times, end=times, text=texts),
    max_size=6)

# The audio length of the body or of the file, likewise with more than two
# decimal places: for the stream directly as seconds, for the file as a
# sample count whose quotient has more than two places (n not divisible by
# 160, since 160 / 16000 == 0.01). The stream stays under
# STREAM_MAX_AUDIO_SECONDS -- the 413 bound is carried by SA-2; here it would
# only hide the response this is about.
stream_lengths = (st.integers(1, 1_700_000).filter(lambda n: n % 10)
                  .map(lambda n: n / 1000))
file_lengths = (st.integers(0, 96_000).filter(lambda n: n % 160)
                | st.integers(0, 96_000))

ENDPOINTS = ("file", "stream")


@st.composite
def cases(draw):
    """Endpoint and its matching audio length -- the file counts samples,
    the stream seconds."""
    endpoint = draw(st.sampled_from(ENDPOINTS))
    return endpoint, draw(file_lengths if endpoint == "file" else stream_lengths)


other_formats = st.from_regex(r"[a-zA-Z0-9_.-]{1,8}", fullmatch=True).filter(
    lambda s: s not in FORMATS)
# The empty value is observable only on the stream (transport reason in the
# module docstring, measured 2026-10-02).
invalid_formats_file = other_formats | st.sampled_from(CASE_VARIANTS)
invalid_formats_stream = invalid_formats_file | st.just("")


# --- The shared way to the two endpoints -------------------------------------

def _response(endpoint, segments, *, language, fmt, length):
    """A dictation response from one of the two endpoints, plus the audio
    length the contract names for ``duration``.

    File: ``audio.decode`` is the seam (no ffmpeg), ``duration`` is the
    length of the decoded samples. Stream: ``duration`` is
    ``session.audio_seconds``, given by the stub.
    """
    if endpoint == "file":
        engine = _EngineStub(segments=segments)
        samples = int(length)
        with _patched(server.audio, "decode",
                      lambda path: np.zeros(samples, dtype=np.float32)):
            response = _client(engine).post(
                "/v1/audio/transcriptions",
                files={"file": ("a.wav", b"attrappe")},
                data={"language": language, "response_format": fmt})
        return response, samples / SR, engine
    session = _SessionStub(segments, length)
    engine = _EngineStub(segments=segments, session=session)
    response = _client(engine).post(
        "/v1/audio/stream", content=b"\0\0",
        params={"language": language, "response_format": fmt})
    return response, float(length), engine


def _text_of(segments):
    """The text of the response, literally from server-api.md:
    ``" ".join(s.text for s in segments).strip()``."""
    return " ".join(s.text for s in segments).strip()


# --- SA-7, verbose_json ------------------------------------------------------

@given(case=cases(), segments=segment_lists, language=st.sampled_from(LANGUAGES))
def test_verbose_json_has_exactly_the_contract_fields(case, segments, language):
    """SA-7: exactly six fields, ``task`` literally ``"transcribe"``, segments
    with exactly four fields and ``id`` from 0, every time value to 2
    decimal places -- as literals, without comparing the two endpoints."""
    endpoint, length = case
    response, duration, _engine = _response(endpoint, segments, language=language,
                                            fmt="verbose_json", length=length)

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == VERBOSE_FIELDS, sorted(set(body) ^ VERBOSE_FIELDS)
    assert body["task"] == "transcribe"
    assert body["language"] == language
    assert body["text"] == _text_of(segments)
    assert body["duration"] == round(duration, 2)
    assert body["duration"] == round(body["duration"], 2)
    ps = body["processing_seconds"]
    assert isinstance(ps, (int, float)) and not isinstance(ps, bool)
    assert ps >= 0
    assert ps == round(ps, 2)

    assert isinstance(body["segments"], list)
    assert len(body["segments"]) == len(segments)
    assert [s["id"] for s in body["segments"]] == list(range(len(segments)))
    for entry, segment in zip(body["segments"], segments):
        assert set(entry) == SEGMENT_FIELDS, sorted(set(entry) ^ SEGMENT_FIELDS)
        assert entry["start"] == round(segment.start, 2)
        assert entry["end"] == round(segment.end, 2)
        assert entry["start"] == round(entry["start"], 2)
        assert entry["end"] == round(entry["end"], 2)
        assert entry["text"] == segment.text

    # The whole response written out, except processing_seconds (a measured
    # time; its form is asserted above).
    assert {k: v for k, v in body.items() if k != "processing_seconds"} == {
        "task": "transcribe",
        "language": language,
        "duration": round(duration, 2),
        "text": _text_of(segments),
        "segments": [
            {"id": i, "start": round(s.start, 2), "end": round(s.end, 2),
             "text": s.text}
            for i, s in enumerate(segments)
        ],
    }


def test_example_verbose_json_with_recalculated_literals():
    """The same as an example with literals, recalculated by hand.

    ``round(1.2345, 2)`` is 1.23, ``round(2.3456, 2)`` is 2.35,
    ``round(3.999, 2)`` is 4.0; 37777 samples at 16 kHz are
    2.3610625 s, to two decimal places 2.36.
    """
    segments = [T.TranscriptSegment(1.2345, 2.3456, "Hallo"),
                T.TranscriptSegment(3.0, 3.999, "Welt.")]
    response, _duration, _engine = _response("file", segments, language="de",
                                             fmt="verbose_json", length=37_777)

    assert response.status_code == 200, response.text
    body = response.json()
    assert {k: v for k, v in body.items() if k != "processing_seconds"} == {
        "task": "transcribe",
        "language": "de",
        "duration": 2.36,
        "text": "Hallo Welt.",
        "segments": [
            {"id": 0, "start": 1.23, "end": 2.35, "text": "Hallo"},
            {"id": 1, "start": 3.0, "end": 4.0, "text": "Welt."},
        ],
    }
    assert body["processing_seconds"] == round(body["processing_seconds"], 2)


# --- SA-7, json and text -----------------------------------------------------

@given(case=cases(), segments=segment_lists, language=st.sampled_from(LANGUAGES))
def test_json_has_exactly_the_field_text(case, segments, language):
    """SA-7: the ``json`` response has EXACTLY ``text`` -- no ``task``, no
    ``segments``, no ``duration``."""
    endpoint, length = case
    response, _duration, _engine = _response(endpoint, segments, language=language,
                                             fmt="json", length=length)

    assert response.status_code == 200, response.text
    assert response.json() == {"text": _text_of(segments)}


@given(case=cases(), segments=segment_lists, language=st.sampled_from(LANGUAGES))
def test_text_is_plain_text_with_the_joined_segments(
        case, segments, language):
    """SA-7 / server-api.md: ``text`` is ``text/plain`` with
    ``" ".join(s.text for s in segments).strip()``."""
    endpoint, length = case
    response, _duration, _engine = _response(endpoint, segments, language=language,
                                             fmt="text", length=length)

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == _text_of(segments)


# --- SA-7, every unknown format is exactly 400 -------------------------------

@given(segments=segment_lists, language=st.sampled_from(LANGUAGES),
       fmt=invalid_formats_file, length=file_lengths)
def test_unknown_format_is_exactly_400_at_the_file_endpoint(segments, language,
                                                            fmt, length):
    """SA-7: EXACTLY 400, not just "no 200 response".

    This is the anchor the differential is missing: ``status_code=401``
    survived two gates, because SA-2 only says "no 200 response". The
    upper/lower case belongs to it (``JSON``, ``Text``, ``verbose_JSON``).
    """
    response, _duration, _engine = _response("file", segments, language=language,
                                             fmt=fmt, length=length)
    assert response.status_code == 400, (fmt, response.status_code, response.text)
    assert set(response.json()) == {"detail"}, response.json()


@given(segments=segment_lists, language=st.sampled_from(LANGUAGES),
       fmt=invalid_formats_stream, length=stream_lengths)
def test_unknown_format_is_exactly_400_on_the_stream(segments, language, fmt,
                                                     length):
    """SA-7, the same anchor on the stream -- here the EMPTY value belongs to
    the axis (transport reason in the module docstring)."""
    response, _duration, engine = _response("stream", segments, language=language,
                                            fmt=fmt, length=length)
    assert response.status_code == 400, (fmt, response.status_code, response.text)
    assert set(response.json()) == {"detail"}, response.json()
    assert engine.sessions == []      # 400 before a session comes into being


@given(case=cases(), segments=segment_lists, language=st.sampled_from(LANGUAGES),
       fmt=st.sampled_from(FORMATS))
def test_the_three_known_formats_are_exactly_200(case, segments, language, fmt):
    """The counter-check: exactly ``json``, ``text`` and ``verbose_json`` are
    200 -- the rejection set is the complement and not everything."""
    endpoint, length = case
    response, _duration, _engine = _response(endpoint, segments, language=language,
                                             fmt=fmt, length=length)
    assert response.status_code == 200, (fmt, response.text)
