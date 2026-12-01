"""
Beat segments of the accompaniment chroma, chroma informativeness, and the excess-fit chord-evidence
DIAGNOSTIC. Nothing here weights chords; chord weights come from chord_hmm.py.

  beat_segments / segment_mean_chroma   the time grid both chord inference and note aggregation use
  informativeness, KAPPA                abstention: a segment whose chroma is near-flat has no usable
                                        harmonic evidence and is not scored
  excess_fit, GAMMA                     Pearson fit to each of the 112 set templates minus the median best
                                        fit of 200 fixed pitch-class permutations of the same chroma. A real
                                        confidence signal against human labels (experiment 5 AUROC 0.79;
                                        reproduced on CASD), kept for two purposes only: the accompaniment
                                        guard's chord criterion (accompaniment.py) and per-beat diagnostics.
                                        Until 2026-12-01 it also produced the chord weights (chord_v1); that
                                        use is retired (revision dcdc67e8 has it).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from chord_vocabulary import K, SETS

# Segment length when fewer than two beats are tracked (a fixed grid instead of beats).
NO_BEATS_GRID_S = 0.5
# Chroma informativeness (1 - normalized entropy) below which a segment abstains. Frozen in experiment 3
# (the 1st percentile of informative synthetic segments); kept unchanged by the bass-aware research.
KAPPA = 0.013909029140657012
# Excess fit a set needs to count as "chord evidence present" for the accompaniment guard.
GAMMA = 0.10
N_PERM = 200
PERM_SEED_BASE = 20261128          # permutation i uses default_rng(PERM_SEED_BASE + i)
EVIDENCE_CHUNK = 400               # rows per evidence matmul (kept for bitwise parity with chord_v1)

PERMS = np.array([np.random.default_rng(PERM_SEED_BASE + i).permutation(12) for i in range(N_PERM)])
_Tc = SETS.binary - SETS.binary.mean(axis=1, keepdims=True)
_Tn = np.linalg.norm(_Tc, axis=1)
# r(pi(v), T) == r(v, pi^-1(T)): permute the templates once rather than every segment.
_inv = np.argsort(PERMS, axis=1)
_TcP = _Tc[:, _inv].transpose(1, 0, 2)               # (P, K, 12)
_FLAT = _TcP.reshape(-1, 12).T                       # (12, P*K)
_DENOM = np.tile(_Tn, N_PERM)


def beat_segments(frame_times: np.ndarray, beat_times: np.ndarray) -> np.ndarray:
    """
    Segment edges (seconds) covering the whole chromagram.

    Tracked beats are used where they exist; outside the tracked span the grid is extrapolated at the
    median inter-beat interval. With fewer than two beats a fixed 0.5 s grid is used. Extrapolated
    segments are reported in diagnostics, never presented as tracked.
    """
    t0, t1 = float(frame_times[0]), float(frame_times[-1]) + 1e-6
    b = np.asarray(beat_times, dtype=float)
    b = b[(b > t0) & (b < t1)]
    if b.size < 2:
        return np.arange(t0, t1 + NO_BEATS_GRID_S, NO_BEATS_GRID_S)
    med = float(np.median(np.diff(b)))
    pre = np.arange(b[0] - med, t0 - med, -med)[::-1]
    post = np.arange(b[-1] + med, t1 + med, med)
    edges = np.concatenate([pre, b, post])
    edges = np.concatenate([[t0], edges[(edges > t0) & (edges < t1)], [t1]])
    return np.unique(edges)


def segment_mean_chroma(chroma: np.ndarray, frame_times: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """chroma (12, n_frames) -> (n_segments, 12) mean over frames inside each segment."""
    idx = np.searchsorted(edges, frame_times, side="right") - 1
    idx = np.clip(idx, 0, len(edges) - 2)
    n = len(edges) - 1
    sums = np.zeros((n, 12))
    np.add.at(sums, idx, chroma.T)
    cnt = np.bincount(idx, minlength=n).astype(float)
    out = np.zeros((n, 12))
    ok = cnt > 0
    out[ok] = sums[ok] / cnt[ok, None]
    for j in np.flatnonzero(~ok):                    # segment shorter than a hop: nearest frame
        c = 0.5 * (edges[j] + edges[j + 1])
        out[j] = chroma[:, int(np.clip(np.searchsorted(frame_times, c), 0, chroma.shape[1] - 1))]
    return out


def informativeness(v: np.ndarray) -> np.ndarray:
    """(n, 12) -> (n,) 1 - normalized entropy of the chroma distribution (0 = flat or silent, 1 = one pitch class)."""
    v = np.asarray(v, dtype=float)
    p = v / np.clip(v.sum(axis=1, keepdims=True), 1e-300, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1)
    out = 1.0 - h / np.log(12.0)
    # Integration correction (2026-12-01): an all-zero chroma vector carries no evidence. The research and
    # chord_v1 code returned 1.0 (maximally informative) for it, because the entropy of an all-zero vector
    # evaluates to 0; one of 22,384 parity-fixture segments is affected.
    out[~(v.sum(axis=1) > 0)] = 0.0
    return out


def excess_fit(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    (n, 12) segment chroma -> Pearson fit r (n, K), permutation-null median best fit m (n,), and excess fit
    c = r - m (n, K) for the 112 pitch-class sets. Bitwise identical to chord_v1's chord_evidence.
    """
    v = np.asarray(v, dtype=float)
    n = v.shape[0]
    vc = v - v.mean(axis=1, keepdims=True)
    vn = np.linalg.norm(vc, axis=1)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        r = np.nan_to_num((vc @ _Tc.T) / (vn[:, None] * _Tn[None, :]))
    m = np.empty(n)
    for a in range(0, n, EVIDENCE_CHUNK):
        b = min(n, a + EVIDENCE_CHUNK)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            rn = np.nan_to_num((vc[a:b] @ _FLAT) / (vn[a:b, None] * _DENOM[None, :]))
        rmax = rn.reshape(b - a, N_PERM, K).max(axis=2)
        rmax.sort(axis=1)
        m[a:b] = np.median(rmax, axis=1)
    return r, m, r - m[:, None]


def evidence_gate(v: np.ndarray) -> np.ndarray:
    """(n,) True where some pitch-class set reaches excess fit GAMMA (chord_v1's former CHORD status)."""
    _, _, c = excess_fit(v)
    return (c >= GAMMA).any(axis=1)


def chord_evidence_share(salience: np.ndarray, frame_times: np.ndarray, active_mask) -> float | None:
    """
    Share of (vocal-active) time whose 0.5 s grid segment passes the excess-fit gate. The accompaniment
    guard's chord criterion; identical to its chord_v1 definition.
    """
    if salience.ndim != 2 or salience.shape[1] == 0 or not np.all(np.isfinite(salience)):
        return None
    edges = beat_segments(frame_times, np.zeros(0))        # < 2 beats -> fixed 0.5 s grid
    gate = evidence_gate(segment_mean_chroma(salience, frame_times, edges))
    seg = np.diff(edges)
    if active_mask is not None and active_mask.size == frame_times.size and active_mask.any():
        idx = np.clip(np.searchsorted(edges, frame_times, side="right") - 1, 0, len(seg) - 1)
        active_seg = np.bincount(idx[active_mask], minlength=len(seg)) > 0
    else:
        active_seg = np.ones(len(seg), dtype=bool)
    tot = float(seg[active_seg].sum())
    if tot <= 0:
        return None
    return float(seg[active_seg & gate].sum() / tot)
