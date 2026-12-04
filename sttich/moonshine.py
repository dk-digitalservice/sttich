"""Moonshine Streaming (German) offline via plain onnxruntime.

The model ships as five ONNX graphs in ORT format (docs/architecture/asr-engine.md,
"Third Engine"): ``frontend`` (audio -> features, with state buffers),
``encoder``, ``adapter`` (-> ``memory``), ``cross_kv`` (cross-attention K/V
once per segment) and ``decoder_kv`` (one token per step, self K/V as
cache). The flow follows ``core/moonshine-streaming-model.cpp`` from
moonshine-ai for the case "one segment at a time": frontend with empty
state, encoder over all features, ``pos_offset`` 0, greedy until EOS or
``ceil(duration * 6.5)`` tokens.

sherpa-onnx cannot handle this streaming architecture (only Moonshine
tiny/base without streaming); so onnxruntime is used directly here -- the
same runtime that is inside sherpa-onnx and that faster-whisper ships with
anyway.

onnxruntime is only imported in ``load`` so that tests and the CLI work
without the ``moonshine`` extra.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# Upper limit of tokens per segment as in the original (``max_seq_len``).
MAX_TOKENS = 448
# Tokens per second of audio, after which decoding stops (original: 6.5).
TOKENS_PER_SECOND = 6.5
# One encoder output step (``memory``) covers 20 ms of audio.
MEMORY_FRAME_SECONDS = 0.020


def load_tokens(path: str | Path) -> list[bytes]:
    """Reads ``tokenizer.bin``: one length (1 or 2 bytes) + bytes per token.

    Length byte 0 is an empty entry; below 128 it is the length itself,
    otherwise a second byte follows and the length is
    ``second*128 + (first-128)``.
    """
    data = Path(path).read_bytes()
    tokens: list[bytes] = []
    i = 0
    while i < len(data):
        first = data[i]
        i += 1
        if first == 0:
            tokens.append(b"")
            continue
        if first < 128:
            length = first
        else:
            length = data[i] * 128 + (first - 128)
            i += 1
        tokens.append(data[i:i + length])
        i += length
    return tokens


def decode_tokens(tokens: list[bytes], ids: list[int]) -> str:
    """Token IDs -> text. ``▁`` marks word starts (SentencePiece style)."""
    raw = b"".join(tokens[i] for i in ids if 0 <= i < len(tokens))
    return raw.decode("utf-8", errors="replace").replace("▁", " ").strip()


class MoonshineModel:
    """The loaded sessions plus config and tokenizer of a model directory."""

    def __init__(self, model_dir: str | Path, num_threads: int = 4) -> None:
        import onnxruntime as ort

        d = Path(model_dir)
        self.config = json.loads((d / "streaming_config.json").read_text())
        self.tokens = load_tokens(d / "tokenizer.bin")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1

        def _session(name: str):
            return ort.InferenceSession(str(d / name), opts,
                                        providers=["CPUExecutionProvider"])

        # The frontend weights are present as a separate graph without inputs;
        # its outputs are the last inputs of the frontend graph.
        self._frontend_weights = _session("frontend.weights.ort").run(None, {})
        self.frontend = _session("frontend.model.ort")
        self._weight_names = [i.name for i in self.frontend.get_inputs()][
            -len(self._frontend_weights):]
        self.encoder = _session("encoder.ort")
        self.adapter = _session("adapter.ort")
        self.cross_kv = _session("cross_kv.ort")
        self.decoder = _session("decoder_kv.ort")

    def _frontend_state(self) -> dict[str, np.ndarray]:
        shapes = self.config["frontend_state_shapes"]
        ints = {"sample_len", "frame_count"}
        return {
            name: np.zeros(shape, np.int64 if name in ints else np.float32)
            for name, shape in shapes.items()
        }

    def transcribe(self, samples: np.ndarray) -> str:
        """One segment (16 kHz, float32 in [-1, 1]) at a time -> text."""
        cfg = self.config
        audio_chunk = np.ascontiguousarray(samples, dtype=np.float32)[None, :]
        feeds = {"audio_chunk": audio_chunk, **self._frontend_state(),
                 **dict(zip(self._weight_names, self._frontend_weights))}
        features = self.frontend.run(None, feeds)[0]
        if features.shape[1] == 0:
            return ""
        encoded = self.encoder.run(None, {"features": features})[0]
        memory = self.adapter.run(
            None, {"encoded": encoded, "pos_offset": np.zeros(1, np.int64)})[0]
        k_cross, v_cross = self.cross_kv.run(None, {"memory": memory})

        depth, heads, head_dim = cfg["depth"], cfg["nheads"], cfg["head_dim"]
        k_self = np.zeros((depth, 1, heads, 0, head_dim), np.float32)
        v_self = k_self.copy()
        duration = memory.shape[1] * MEMORY_FRAME_SECONDS
        max_tokens = min(math.ceil(duration * TOKENS_PER_SECOND), MAX_TOKENS)

        ids: list[int] = []
        token = cfg["bos_id"]
        for _ in range(max_tokens):
            logits, k_self, v_self = self.decoder.run(None, {
                "token": np.array([[token]], np.int64),
                "k_self": k_self, "v_self": v_self,
                "out_k_cross": k_cross, "out_v_cross": v_cross,
            })
            token = int(logits[0, -1].argmax())
            if token == cfg["eos_id"]:
                break
            ids.append(token)
        return decode_tokens(self.tokens, ids)


def load(model_dir: str | Path, num_threads: int = 4) -> MoonshineModel:
    return MoonshineModel(model_dir, num_threads=num_threads)
