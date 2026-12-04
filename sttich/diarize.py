"""Speaker diarization via embedding + spectral clustering (offline, ONNX).

Previously, sherpa's ``OfflineSpeakerDiarization`` (pyannote segmentation +
one embedding per segment + ``FastClustering``) was used. On German telephone
audio it regularly merged two speakers, ALTHOUGH the embeddings separate the
voices clearly (measured: intra-speaker cosine ~0.8, inter ~0.3) — the
weakness lay in the coarse clustering, not in the model.

This pipeline exploits the separation sharpness:
  Silero VAD -> speech regions
  -> fine, overlapping windows (WINDOW/HOP)
  -> one speaker embedding (sherpa SpeakerEmbeddingExtractor) per window
  -> spectral clustering on the cosine affinity (global structure, robust
     against noisy individual windows)
  -> merge windows into speaker segments.

The number of speakers comes from ``num_speakers`` or is estimated via NME-SC
(auto-tuning of the affinity neighbourhood, Park et al. 2019): Instead of a
fixed threshold, the neighbourhood count ``p`` is scanned and the one with the
cleanest (relatively largest) eigengap is chosen — robust against strongly
unequal speech shares, where the simple eigengap underestimates the number of
speakers. Clustering is done on the affinity found this way, reduced to the
strongest neighbours.

sherpa-onnx is imported only at runtime (as in transcribe.py); the pure
helpers thus remain testable without a heavy dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy import sparse

from . import audio
from .models import ModelPaths
from .transcribe import _speech_regions

# Windows for the embedding extraction. 2 s yields stable voice vectors,
# 1 s hop gives enough temporal resolution for speaker changes.
WINDOW_SECONDS = 2.0
HOP_SECONDS = 1.0

# Upper bound for the automatic speaker estimate.
MAX_AUTO_SPEAKERS = 10

# NME-SC: largest neighbourhood count that is scanned during the auto-tuning
# of the affinity (Park et al. 2019). Higher values add little in practice.
NME_P_MAX = 40


@dataclass
class SpeakerSegment:
    """A speaker time window (seconds) with a numeric speaker index."""

    start: float
    end: float
    speaker: int


# --- pure helpers (tested) ---------------------------------------------------

def _windows(
    regions: list[tuple[float, float]],
    win: float = WINDOW_SECONDS,
    hop: float = HOP_SECONDS,
) -> list[tuple[float, float]]:
    """Splits speech regions into fine, overlapping windows (seconds).

    Regions shorter than ``win`` are taken over as a single window; longer ones
    are covered in ``hop`` steps, the last window ends at the region end.
    """
    out: list[tuple[float, float]] = []
    for r0, r1 in regions:
        if r1 - r0 <= win:
            out.append((r0, r1))
            continue
        t = r0
        while t + win <= r1 + 1e-6:
            out.append((t, min(t + win, r1)))
            t += hop
    return out


def _merge_windows(
    windows: list[tuple[float, float]],
    labels: list[int],
    hop: float = HOP_SECONDS,
) -> list[tuple[float, float, int]]:
    """Merges consecutive windows with the same label into segments.

    A new segment starts at a label change or when the temporal gap to the
    predecessor is larger than ``hop`` (e.g. across a speech pause).
    """
    segs: list[tuple[float, float, int]] = []
    for (s, e), lab in zip(windows, labels):
        lab = int(lab)
        if segs and segs[-1][2] == lab and s <= segs[-1][1] + hop + 1e-6:
            ps, pe, pl = segs[-1]
            segs[-1] = (ps, max(pe, e), pl)
        else:
            segs.append((s, e, lab))
    return segs


def _renumber_segments(
    segments: list[tuple[float, float, int]]
) -> list[tuple[float, float, int]]:
    """Renumbers speaker labels 0-based by first occurrence."""
    order: dict[int, int] = {}
    out: list[tuple[float, float, int]] = []
    for s, e, lab in segments:
        if lab not in order:
            order[lab] = len(order)
        out.append((s, e, order[lab]))
    return out


def _topp_order(sim: np.ndarray, p_max: int) -> np.ndarray:
    """Columns of the ``p_max`` strongest neighbours per row, sorted descending.

    Computed once for the whole NME scan; the top-``p`` neighbours are then the
    first ``p`` columns each. The row itself never counts as a neighbour.
    """
    A = np.clip(sim, 0.0, None).astype(float)
    np.fill_diagonal(A, -1.0)
    n = A.shape[0]
    p_max = max(1, min(p_max, n - 1))
    idx = np.argpartition(-A, p_max - 1, axis=1)[:, :p_max]
    vals = np.take_along_axis(A, idx, axis=1)
    return np.take_along_axis(idx, np.argsort(-vals, axis=1, kind="stable"), axis=1)


def _binarize_topp(
    sim: np.ndarray, p: int, binary: bool = True, order: Optional[np.ndarray] = None
) -> sparse.csr_matrix:
    """Reduces the affinity to the ``p`` strongest neighbours per row.

    Per row keep the ``p`` largest values (without self-similarity) and
    symmetrize (maximum). ``binary=True`` sets the kept edges to 1 (for the
    k estimate), ``binary=False`` keeps the cosine values (for the
    clustering). Sparse: for long meetings (90 min ~ 5000 windows) every dense
    N x N copy per ``p`` would be expensive.
    """
    n = sim.shape[0]
    p = max(1, min(p, n - 1))
    if order is None or order.shape[1] < p:
        order = _topp_order(sim, p)
    rows = np.repeat(np.arange(n), p)
    cols = order[:, :p].ravel()
    vals = np.ones(rows.size) if binary else np.clip(sim[rows, cols], 0.0, None)
    M = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return M.maximum(M.T).tocsr()


def _laplacian_eigvals(A, m: int) -> np.ndarray:
    """Smallest ``m+1`` eigenvalues of the normalized Laplacian (ascending).

    L = I - D^-1/2 A D^-1/2. Important: instead of the smallest eigenvalues of
    L (ARPACK "SA", converges poorly, aborted on 90 min without a result) look
    for the largest of the sparse normalized adjacency S = D^-1/2 A D^-1/2;
    eig(L) = 1 - eig(S).
    """
    n = A.shape[0]
    d = np.asarray(A.sum(axis=1)).ravel()
    d_inv_sqrt = 1.0 / np.sqrt(d + 1e-9)
    if n > 60:
        from scipy.sparse.csgraph import connected_components
        from scipy.sparse.linalg import ArpackNoConvergence, eigsh

        A = sparse.csr_matrix(A)
        # Every connected component is an eigenvalue 0 of L. If there are more
        # than m+1 of them, all sought eigenvalues are 0; ARPACK would fail on
        # that highly degenerate eigenspace without a result.
        n_comp, _ = connected_components(A, directed=False)
        if n_comp >= m + 1:
            return np.zeros(m + 1)
        D = sparse.diags(d_inv_sqrt)
        try:
            vals = eigsh(D @ A @ D, k=min(m + 1, n - 1), which="LA",
                         return_eigenvectors=False)
            return np.sort(1.0 - vals)
        except ArpackNoConvergence:
            pass  # rare: then compute densely (slow, but safe)
    A = A.toarray() if sparse.issparse(A) else np.asarray(A, dtype=float)
    L = np.eye(n) - (A * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    L = 0.5 * (L + L.T)  # numerical symmetry
    return np.sort(np.linalg.eigvalsh(L))[: m + 1]


def _nme_table(
    sim: np.ndarray, max_k: int
) -> tuple[list[int], list[int], list[float]]:
    """NME-SC scan: for every neighbourhood count ``p`` -> (k_p, ratio r=p/g_p).

    ``k_p`` is the eigengap estimate on the binary top-``p`` affinity, ``g_p``
    the largest eigengap. The ``p`` with the minimal ``r`` has the relatively
    cleanest gap and yields the robust speaker count.
    """
    n = sim.shape[0]
    p_max = min(NME_P_MAX, n - 1)
    order = _topp_order(sim, p_max)
    ps: list[int] = []
    ks: list[int] = []
    rs: list[float] = []
    for p in range(2, p_max + 1):
        eig = _laplacian_eigvals(_binarize_topp(sim, p, order=order), min(max_k, n - 1))
        gaps = np.diff(eig)
        if gaps.size == 0:
            continue
        g = float(gaps.max())
        ps.append(p)
        ks.append(int(np.argmax(gaps) + 1))
        rs.append(p / g if g > 1e-9 else float("inf"))
    return ps, ks, rs


def _nme_select(
    sim: np.ndarray,
    max_k: int = MAX_AUTO_SPEAKERS,
    forced_k: Optional[int] = None,
) -> tuple[int, int]:
    """Returns ``(k, p*)``: ``p*`` = neighbourhood with the cleanest eigengap.

    Without ``forced_k``, ``k`` comes from the globally best ``p*``. With
    ``forced_k``, ``p*`` is chosen among the ``p`` whose eigengap yields this
    ``k`` (fallback: globally best ``p``) — so the affinity reduction matches
    the given speaker count.
    """
    n = sim.shape[0]
    if n <= 2:
        return (forced_k or 1), 1
    ps, ks, rs = _nme_table(sim, max_k)
    if not ps:
        return (forced_k or 1), 1
    if forced_k:
        cand = [(r, p) for p, k, r in zip(ps, ks, rs) if k == forced_k]
        if cand:
            return forced_k, min(cand)[1]
        return forced_k, ps[int(np.argmin(rs))]
    i = int(np.argmin(rs))
    return ks[i], ps[i]


# --- embedding + clustering (glue over external models) ----------------------

def _embedding_extractor(model: str, num_threads: int):
    import sherpa_onnx

    return sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model, num_threads=num_threads)
    )


def _embed(extractor, samples: np.ndarray) -> np.ndarray:
    stream = extractor.create_stream()
    stream.accept_waveform(audio.TARGET_SAMPLE_RATE, samples)
    stream.input_finished()
    vec = np.asarray(extractor.compute(stream), dtype=np.float64)
    return vec / (np.linalg.norm(vec) + 1e-9)


def _cluster(affinity: sparse.csr_matrix, k: int) -> np.ndarray:
    """Spectral clustering on the (sparse, non-negative) top-p affinity."""
    if k <= 1:
        return np.zeros(affinity.shape[0], dtype=int)
    from sklearn.cluster import SpectralClustering

    affinity = sparse.lil_matrix(affinity)
    affinity.setdiag(1.0)
    sc = SpectralClustering(
        n_clusters=k,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=0,
    )
    return sc.fit_predict(affinity.tocsr())


def diarize(
    samples: np.ndarray,
    models: ModelPaths,
    num_speakers: Optional[int] = None,
    num_threads: int = 4,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> list[SpeakerSegment]:
    """Runs the diarization and returns sorted speaker windows.

    Returns ``SpeakerSegment`` sorted by start time with a 0-based speaker index
    numbered consecutively by first occurrence.
    """
    sr = audio.TARGET_SAMPLE_RATE
    regions = _speech_regions(samples, models.vad, num_threads)
    wins = _windows(regions)
    if not wins:
        return []

    extractor = _embedding_extractor(models.embedding, num_threads)
    total = len(wins)
    if on_progress:
        on_progress(0, total)

    vecs: list[np.ndarray] = []
    for i, (s, e) in enumerate(wins, start=1):
        chunk = samples[int(s * sr) : int(e * sr)]
        vecs.append(_embed(extractor, chunk))
        if on_progress:
            on_progress(i, total)
    embs = np.array(vecs)

    sim = embs @ embs.T
    forced = num_speakers if (num_speakers and num_speakers > 0) else None
    k, p_star = _nme_select(sim, forced_k=forced)
    labels = _cluster(_binarize_topp(sim, p_star, binary=False), k)

    merged = _merge_windows(wins, list(labels))
    merged.sort(key=lambda seg: seg[0])
    merged = _renumber_segments(merged)

    segments = [SpeakerSegment(start=s, end=e, speaker=lab) for s, e, lab in merged]
    return segments
