# why: AE-6
"""Test for the TIMING of the three rejections in ``server.Engine.__init__``
(docs/architecture/asr-engine.md: "the rejection comes before ASSEMBLY, not
just before the loader" and "``--compute-type`` deliberately has NO
``choices``").

AE-6 -- for EVERY rejected start configuration (``engine`` outside
``ENGINES``; ``parakeet`` with ``device=cuda``; ``parakeet`` with
``compute_type`` not equal to ``"int8"``) the start ends with an error, and
neither a loader of either engine NOR ``models.download()`` NOR
``models.resolve_paths()`` has been called; and for every construction with
passed model paths (``paths is not None``), ``download`` and
``resolve_paths`` are never called at all.

The GAP that this test closes is the TIMING: AE-5 (pinned in
tests/test_server_engine.py) pins the rejection itself and only says "before
any loader is called" -- but ``models.download`` is not a loader, and that
is exactly where the ~640 MB from the sherpa releases hang. A failed start
that first downloads and then aborts would remain green.

The ORACLE is therefore a state predicate over four records: the stub of the
assembly module (``_Assembly`` -- ONE record for ``download`` AND
``resolve_paths``, in call order) and the two loader stubs. Both loaders
belong in EVERY call: passing only one lets the other become real (1.6 GB
from HuggingFace or 640 MB from GitHub -- asr-engine.md, "two loader seams
are two ways to the network"). The exception KIND (``ValueError``) is
checked, NEVER its text: the messages remain unpinned.

The three sets are also checked in the other direction
(``test_exactly_these_three_sets_are_rejected``): everything else is
ACCEPTED -- in particular ``faster-whisper`` with ANY ``compute_type`` and
ANY ``device``, including ``cuda`` and ``float32``. There is nothing to
reject there; the value reaches the loader. A test that expected an
exception there would check a rule that does not exist.

Axes: the three rejections in every order and in COMBINATION (``cuda`` AND
``float32`` at the same time); engine names that differ only in
capitalization ("Parakeet", "PARAKEET") or in a space; ``compute_type`` as a
free string including "INT8" and "Int8" (the flag deliberately has no
``choices``, the check is ``!= "int8"`` and NO whitelist); ``device`` as a
free string; ``threads``; ``paths`` passed and not passed; and the MISSING
flag (the default start).

No network, no model cache, no model, no real VAD, no thread: the seams are
the assembly module, both loaders, the VAD factory, and the queue.
"""

import contextlib
from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from sttich import models, server

# The allowed set, spelled out instead of imported -- so it is itself
# pinned (test_contract_engines_is_the_tuple_from_the_spec).
# (changed 2026-10-07: third engine moonshine, asr-engine.md "Third Engine")
ALLOWED_ENGINES = ("faster-whisper", "parakeet", "moonshine")

PATHS = models.ModelPaths(
    vad="vad-attrappe.onnx", embedding="emb-attrappe.onnx",
    encoder="encoder-attrappe.onnx", decoder="decoder-attrappe.onnx",
    joiner="joiner-attrappe.onnx", tokens="tokens-attrappe.txt")


# --- Toolkit ----------------------------------------------------------------

@contextlib.contextmanager
def _patched(obj, name, value):
    """``setattr`` with rollback.

    Not pytest's ``monkeypatch``: that is function-scoped and does not play
    well with ``@given`` (HealthCheck.function_scoped_fixture).
    """
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


# --- The stubs -----------------------------------------------------------

class _Assembly:
    """Stub of the assembly module ``server.models``.

    ``Engine.__init__`` reads exactly two names from it at call time; both
    write to ONE record, so "the record is empty" is a single guarantee and
    the ORDER is checked as well.
    """

    def __init__(self, paths):
        self._paths = paths
        self.calls = []
        self.ModelPaths = models.ModelPaths

    def download(self, engines):
        self.calls.append(("download", list(engines)))

    def resolve_paths(self, engine=None):
        self.calls.append(("resolve_paths", engine))
        return self._paths


class _Pipeline:
    """Stub of the faster-whisper pipeline: exactly the two points the start
    uses -- the chain ``model.model.device`` and the warm-up."""

    def __init__(self, resolved):
        self.model = SimpleNamespace(model=SimpleNamespace(device=resolved))
        self.calls = []

    def transcribe(self, samples, **kw):
        assert isinstance(samples, np.ndarray), type(samples)
        assert samples.dtype == np.float32, samples.dtype
        self.calls.append(dict(kw))
        return iter(()), None


class _Loader:
    """Stub of the faster-whisper loader: records WHAT reached it."""

    def __init__(self, pipeline):
        self._pipeline = pipeline
        self.calls = []

    def __call__(self, *args, **kw):
        self.calls.append((args, dict(kw)))
        return self._pipeline


class _Recognizer:
    """Stub of the Recognizers. Every attribute access is an error: for
    Parakeet the start reads NO attribute of the pipeline (asr-engine.md)."""

    def __getattr__(self, name):
        raise AssertionError(f"the start read recognizer.{name}")


class _RecognizerLoader:
    """Stub of the Parakeet loader: records WHAT reached it."""

    def __init__(self, recognizer):
        self._recognizer = recognizer
        self.calls = []

    def __call__(self, *args, **kw):
        self.calls.append((args, dict(kw)))
        return self._recognizer


class _VadFactory:
    """Stub of the VAD factory: the start builds no VAD, so it is never
    called."""

    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kw):
        self.calls.append((args, dict(kw)))
        return SimpleNamespace()


class _Gpu:
    """Stub of the queue: no thread.

    A property test builds hundreds of engines; ``GpuQueue`` has no stop and
    its workers are daemon threads in ``get()``
    (docs/architecture/testing.md).
    """


# --- The start ---------------------------------------------------------------

_Seams = namedtuple("_Seams", "assembly pipeline loader recognizer_loader factory")
_Config = namedtuple("_Config", "engine device compute_type threads paths flag_missing")


@contextlib.contextmanager
def _seams(resolved="cuda"):
    """All four seams fresh, the assembly as a recording stub.

    Replacing ``server.models`` with the stub replaces the assembly
    COMPLETELY: in the whole module there are exactly two usages at call
    time plus one type annotation.
    """
    assembly = _Assembly(PATHS)
    pipeline = _Pipeline(resolved)
    with _patched(server, "models", assembly), _patched(server, "GpuQueue", _Gpu):
        yield _Seams(assembly, pipeline, _Loader(pipeline),
                     _RecognizerLoader(_Recognizer()), _VadFactory())


def _build(seams, config):
    """``Engine`` positionally as in the existing code, all four seams set."""
    extra = {} if config.flag_missing else {"engine": config.engine}
    return server.Engine(config.compute_type, config.threads, config.device,
                         loader=seams.loader,
                         recognizer_loader=seams.recognizer_loader,
                         # (changed 2026-10-07: same stub as seam for the
                         # third engine moonshine)
                         moonshine_loader=seams.recognizer_loader,
                         paths=config.paths, vad_factory=seams.factory,
                         **extra)


def _effective_engine(config):
    """Without the flag the engine is faster-whisper (default)."""
    return ALLOWED_ENGINES[0] if config.flag_missing else config.engine


def _rejected(config):
    """The three sets from asr-engine.md, rewritten here.

    ``!= "int8"`` and NO whitelist: an "INT8" must not pass silently.
    """
    engine = _effective_engine(config)
    # (changed 2026-10-07: moonshine computes like parakeet, CPU/int8 only)
    cpu_only = engine in ("parakeet", "moonshine")
    return (engine not in ALLOWED_ENGINES
            or (cpu_only and config.device == "cuda")
            or (cpu_only and config.compute_type != "int8"))


# --- The axes --------------------------------------------------------------

_FOREIGN_NAMES = ("Parakeet", "PARAKEET", "parakeet ", " parakeet", "para keet",
                  "Faster-Whisper", "FASTER-WHISPER", "faster_whisper",
                  "fasterwhisper", "whisper", "", "int8", "cuda", "parakeet-v3")
_DEVICES = ("auto", "cuda", "cpu")
_FOREIGN_DEVICES = ("CUDA", "Cuda", "cuda:0", "gpu", "")
_COMPUTE_KINDS = ("int8", "float32", "float16", "int8_float16")
_FOREIGN_COMPUTE_KINDS = ("INT8", "Int8", "iNt8", " int8", "int8 ", "INT8 ", "")

_foreign_engines = st.one_of(
    st.sampled_from(_FOREIGN_NAMES),
    st.text(max_size=12)).filter(lambda s: s not in ALLOWED_ENGINES)
_devices = st.one_of(st.sampled_from(_DEVICES),
                     st.sampled_from(_FOREIGN_DEVICES),
                     st.text(max_size=8))
_compute_kinds = st.one_of(st.sampled_from(_COMPUTE_KINDS),
                           st.sampled_from(_FOREIGN_COMPUTE_KINDS),
                           st.text(max_size=10))
_threads = st.integers(min_value=1, max_value=32)
_paths = st.sampled_from((None, PATHS))

# Every configuration, rejected or not -- also with the missing flag.
configs = st.builds(
    _Config, engine=st.one_of(st.sampled_from(ALLOWED_ENGINES), _foreign_engines),
    device=_devices, compute_type=_compute_kinds, threads=_threads, paths=_paths,
    flag_missing=st.booleans())

# The three rejections, each on its own and in combination.
rejected = st.one_of(
    # (1) Engine outside ENGINES -- independent of device and compute_type.
    st.builds(_Config, engine=_foreign_engines, device=_devices,
              compute_type=_compute_kinds, threads=_threads, paths=_paths,
              flag_missing=st.just(False)),
    # (2) parakeet on the GPU -- also combined with a wrong compute kind.
    st.builds(_Config, engine=st.just("parakeet"), device=st.just("cuda"),
              compute_type=_compute_kinds, threads=_threads, paths=_paths,
              flag_missing=st.just(False)),
    # (3) parakeet without int8 -- also combined with device=cuda.
    st.builds(_Config, engine=st.just("parakeet"), device=_devices,
              compute_type=_compute_kinds.filter(lambda c: c != "int8"),
              threads=_threads, paths=_paths, flag_missing=st.just(False)),
).filter(_rejected)

# What is ACCEPTED: faster-whisper with everything, parakeet only CPU and
# int8.
accepted = st.one_of(
    st.builds(_Config, engine=st.just("faster-whisper"), device=_devices,
              compute_type=_compute_kinds, threads=_threads, paths=_paths,
              flag_missing=st.booleans()),
    st.builds(_Config, engine=st.just("faster-whisper"),
              device=st.one_of(st.sampled_from(_FOREIGN_DEVICES),
                               st.text(max_size=8)),
              compute_type=st.one_of(st.sampled_from(_FOREIGN_COMPUTE_KINDS),
                                     st.text(max_size=10)),
              threads=_threads, paths=_paths, flag_missing=st.just(False)),
    st.builds(_Config, engine=st.just("parakeet"),
              device=st.sampled_from(("auto", "cpu")),
              compute_type=st.just("int8"), threads=_threads, paths=_paths,
              flag_missing=st.just(False)),
).filter(lambda k: not _rejected(k))


# --- The TIMING: the rejection comes before assembly and loading ---------------

@given(config=rejected)
def test_rejection_happens_before_assembly_and_both_loaders(config):
    """Four records empty -- a failed start does not first download 640 MB."""
    with _seams() as seams:
        with pytest.raises(ValueError):          # the KIND, never the text
            _build(seams, config)
        assert seams.assembly.calls == [], "the assembly ran"
        assert seams.loader.calls == [], "the faster-whisper loader ran"
        assert seams.recognizer_loader.calls == [], "the Parakeet loader ran"
        assert seams.pipeline.calls == [], "there was a warm-up"


@given(config=configs)
def test_exactly_these_three_sets_are_rejected(config):
    """Both directions: only the three sets end with ``ValueError``, and
    where rejection happens, nothing happened before."""
    expected = _rejected(config)
    with _seams() as seams:
        try:
            _build(seams, config)
        except ValueError:
            assert expected, "accepted configuration rejected"
            assert seams.assembly.calls == []
            assert seams.loader.calls == []
            assert seams.recognizer_loader.calls == []
        else:
            assert not expected, "rejected configuration accepted"


# --- With provided paths the assembly is gone entirely ---------------------

@given(config=accepted)
def test_with_provided_paths_assembly_never_runs(config):
    """``paths is not None`` -- neither ``download`` nor ``resolve_paths``."""
    config = config._replace(paths=PATHS)
    with _seams() as seams:
        engine = _build(seams, config)
        assert seams.assembly.calls == []
        assert engine.paths is PATHS
        _check_the_loader(seams, config, PATHS)


@given(config=rejected)
def test_with_provided_paths_even_a_failed_start_loads_nothing(config):
    """The same guarantee for the rejected half."""
    config = config._replace(paths=PATHS)
    with _seams() as seams:
        with pytest.raises(ValueError):
            _build(seams, config)
        assert seams.assembly.calls == []


@given(config=accepted)
def test_without_paths_start_assembles_exactly_once_and_after(config):
    """``paths is None``: first ``download``, then ``resolve_paths`` -- and
    both only AFTER the three rejections are done."""
    config = config._replace(paths=None)
    engine_name = _effective_engine(config)
    with _seams() as seams:
        engine = _build(seams, config)
        assert seams.assembly.calls == [
            ("download", ["parakeet"] if engine_name == "parakeet" else []),
            ("resolve_paths", engine_name)]
        assert engine.paths is PATHS
        _check_the_loader(seams, config, PATHS)


def _check_the_loader(seams, config, paths):
    """The anchor: the accepted construction really ran through, and the
    loader of the OTHER engine was not called."""
    if _effective_engine(config) == "parakeet":
        assert seams.recognizer_loader.calls == [
            ((paths,), {"num_threads": config.threads})]
        assert seams.loader.calls == []
        assert seams.pipeline.calls == [], "Parakeet has no warm-up"
    else:
        assert seams.loader.calls == [
            ((), {"compute_type": config.compute_type,
                  "num_threads": config.threads, "device": config.device})]
        assert seams.recognizer_loader.calls == []
        assert len(seams.pipeline.calls) == 1, "one warm-up"
    assert seams.factory.calls == [], "the start builds no VAD"


# --- The contract of the allowed set -----------------------------------------

def test_contract_engines_is_the_tuple_from_the_spec():
    """``ENGINES`` is the tuple from asr-engine.md, in this order."""
    assert server.ENGINES == ALLOWED_ENGINES
    assert isinstance(server.ENGINES, tuple)
