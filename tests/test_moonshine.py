"""Engine moonshine (docs/architecture/asr-engine.md, "Third Engine"): Tokenizer, step,
startup in the server, model assembly.

No model, no onnxruntime, no network: the step gets a
model mock and a fixed VAD response, the server a loader mock,
the assembly a temporary cache directory and a download replacement.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from sttich import audio, models, moonshine, server
from sttich import transcribe as T

SR = audio.TARGET_SAMPLE_RATE


# --- Tokenizer -----------------------------------------------------------------

def _bin(tokens):
    """Encodes tokens like tokenizer.bin: length (1 or 2 bytes) + bytes."""
    out = bytearray()
    for t in tokens:
        if len(t) < 128:
            out.append(len(t))
        else:
            out += bytes([128 + len(t) % 128, len(t) // 128])
        out += t
    return bytes(out)


def test_load_tokens_reads_empty_short_and_long_entries(tmp_path):
    lang = "x".encode() * 300
    tokens = [b"", "▁Hallo".encode(), b"!", lang, "▁Fläche".encode()]
    path = tmp_path / "tokenizer.bin"
    path.write_bytes(_bin(tokens))
    assert moonshine.load_tokens(path) == tokens


def test_decode_tokens_sets_word_boundaries_and_skips_foreign_ids():
    tokens = [b"", "▁Hallo".encode(), b",", "▁Welt".encode(), "äh".encode()]
    assert moonshine.decode_tokens(tokens, [1, 2, 3, 99, -1]) == "Hallo, Welt"
    assert moonshine.decode_tokens(tokens, [4]) == "äh"
    assert moonshine.decode_tokens(tokens, []) == ""


# --- The step ------------------------------------------------------------------

class _Model:
    """Mock of MoonshineModel: records the length of each segment."""

    def __init__(self, texts):
        self.texts = list(texts)
        self.lengths = []

    def transcribe(self, samples):
        self.lengths.append(len(samples))
        return self.texts.pop(0)


@pytest.fixture
def regions(monkeypatch):
    """Fixed VAD response; records the upper bound it was asked with."""
    asked = []
    answer = []

    def _regions(samples, vad_model, num_threads, max_speech_seconds=T.BLOCK_MAX_SECONDS):
        asked.append(max_speech_seconds)
        return list(answer)

    monkeypatch.setattr(T, "_speech_regions", _regions)
    return SimpleNamespace(asked=asked, answer=answer)


PATHS = models.ModelPaths(vad="vad.onnx", embedding="emb.onnx", moonshine_dir="ms")


def test_dictation_one_segment_per_vad_region_with_global_times(regions):
    regions.answer[:] = [(0.5, 2.0), (3.0, 4.5), (5.0, 6.0)]
    model = _Model(["Hallo Welt.", "", "Zweiter Satz."])
    runs = []
    segs = T.transcribe_moonshine(
        np.zeros(8 * SR, np.float32), PATHS, pipeline=model, window_seconds=None,
        run=lambda step: runs.append(1) or step())
    assert [(s.start, s.end, s.text) for s in segs] == [
        (0.5, 2.0, "Hallo Welt."), (5.0, 6.0, "Zweiter Satz.")]
    assert model.lengths == [int(1.5 * SR), int(1.5 * SR), int(1.0 * SR)]
    assert runs == [1], "a dictation is exactly ONE queue entry"
    assert regions.asked == [T.MOONSHINE_REGION_MAX_SECONDS]


def test_meeting_windows_carry_their_offset(regions):
    regions.answer[:] = [(1.0, 2.0)]
    samples = np.zeros(300 * SR, np.float32)
    windows = T._fw_windows(samples, T.FW_WINDOW_SECONDS)
    model = _Model([f"F{i}" for i in range(len(windows))])
    blocks = []
    segs = T.transcribe_moonshine(samples, PATHS, pipeline=model,
                                  on_block=lambda d, n: blocks.append((d, n)))
    assert [s.start for s in segs] == [i0 / SR + 1.0 for i0, _ in windows]
    assert [s.text for s in segs] == [f"F{i}" for i in range(len(windows))]
    assert blocks[0] == (0, len(windows)) and blocks[-1] == (len(windows), len(windows))


def test_under_100_ms_yields_nothing_and_no_model(regions):
    assert T.transcribe_moonshine(np.zeros(SR // 10 - 1, np.float32), PATHS,
                                  pipeline=None) == []


# --- Startup in the server -------------------------------------------------------

class _Loader:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kw):
        self.calls.append((args, kw))
        return SimpleNamespace(name="moonshine-attrappe")


def _forbidden(*_a, **_kw):
    raise AssertionError("wrong loader called")


def test_engine_moonshine_loads_exactly_its_model_once(monkeypatch):
    monkeypatch.setattr(server, "GpuQueue", lambda: SimpleNamespace())
    loader = _Loader()
    engine = server.Engine("int8", 3, "cpu", engine="moonshine", loader=_forbidden,
                           recognizer_loader=_forbidden, moonshine_loader=loader,
                           paths=PATHS, vad_factory=_forbidden)
    assert loader.calls == [((PATHS,), {"num_threads": 3})]
    assert (engine.model, engine.device) == (T.MOONSHINE_MODEL, "cpu")
    assert engine.transcribe_fn is T.transcribe_moonshine
    assert engine.pipeline.name == "moonshine-attrappe"


@pytest.mark.parametrize("device,compute_type", [("cuda", "int8"), ("cpu", "float32"),
                                                 ("auto", "INT8")])
def test_engine_moonshine_only_cpu_and_int8(device, compute_type):
    loader = _Loader()
    with pytest.raises(ValueError):
        server.Engine(compute_type, 4, device, engine="moonshine", loader=_forbidden,
                      recognizer_loader=_forbidden, moonshine_loader=loader,
                      paths=PATHS, vad_factory=_forbidden)
    assert loader.calls == []


def test_engine_moonshine_without_paths_fetches_its_model(monkeypatch):
    monkeypatch.setattr(server, "GpuQueue", lambda: SimpleNamespace())
    fetched = []
    monkeypatch.setattr(server, "models", SimpleNamespace(
        download=lambda engines: fetched.append(("download", engines)),
        resolve_paths=lambda engine: fetched.append(("resolve", engine)) or PATHS))
    server.Engine("int8", 4, "cpu", engine="moonshine", loader=_forbidden,
                  recognizer_loader=_forbidden, moonshine_loader=_Loader(),
                  vad_factory=_forbidden)
    assert fetched == [("download", ["moonshine"]), ("resolve", "moonshine")]


def test_cli_form_accepts_moonshine():
    args = server._build_parser().parse_args(["--engine", "moonshine", "--device", "cpu"])
    assert (args.engine, args.device) == ("moonshine", "cpu")


# --- Assembly --------------------------------------------------------------------

def test_files_spec_loads_only_missing_files_under_the_base_url(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "CACHE_DIR", tmp_path)
    spec = models.MOONSHINE_SPEC
    existing = tmp_path / spec.expected[0]
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"da")
    loaded = []

    def _download(url, dest):
        loaded.append((url, dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")

    monkeypatch.setattr(models, "_download", _download)
    models.download_spec(spec)
    assert len(loaded) == len(spec.expected) - 1
    for url, dest in loaded:
        name = dest.name
        assert url == f"{spec.url}/{name}"
        assert dest == tmp_path / models._MOONSHINE_DIR / name


def test_resolve_paths_moonshine_and_the_cli_does_not_see_it(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "CACHE_DIR", tmp_path)
    for spec in (*models.CORE_MODELS, models.MOONSHINE_SPEC):
        for rel in spec.expected:
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_bytes(b"x")
    paths = models.resolve_paths(engine="moonshine")
    assert paths.moonshine_dir == str(tmp_path / models._MOONSHINE_DIR)
    assert paths.encoder is None and paths.whisper_encoder is None
    assert models.installed_engines() == [], "moonshine is not a CLI engine"
