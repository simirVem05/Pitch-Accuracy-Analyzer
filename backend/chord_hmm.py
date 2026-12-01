"""
Chord inference: per-beat weights over the 132 root-and-quality interpretations from the accompaniment
chroma, the bass stem and temporal context. Never reads the vocal.

  acoustic   A_t(i) = cosine(v_t, binary template of interpretation i)        (set-mates share it)
  bass       b~_t   = q_t b_t + (1 - q_t)/12                                   (q_t = 0 -> uniform -> neutral)
             B_t(i) = log(12 * sum_iv b~_t[(root_i + iv) % 12] * P(iv | quality_i))
             P: 0.60 on the root, 0.02 on each non-chord interval, the rest shared by the other chord tones
  logits     g_t(i) = A_t(i) / 0.05 + 2.0 * B_t(i);   g_t = 0 (flat) where chroma informativeness < KAPPA
  temporal   P(s_t = j | s_{t-1} = i) = 0.5 [i = j] + 0.5 S(i -> j),  S = learned rotation-invariant switch
             distribution (axis1_transitions.json); forward-backward MARGINALS (not Viterbi)
  outputs    w_t(i); H_t = sum_i w_t(i) row_i (each interpretation's own Table B row); rule band
             lo/hi = sum_i w_t(i) band_i; chord-identity spread over interpretations with w >= 0.1

This is configuration F_pyin at the intermediate (MSE) operating point, selected on dev and frozen in
ml/experiments/axis1_bass_aware_inference/results/frozen_audio.json; evaluated once in
docs/research/bass-aware-chord-inference/ablation_results.md. The weights are relative harmonic
plausibilities, NOT calibrated probabilities (top-interpretation ECE 0.11-0.17 on evaluation sets; the root
marginal is closer to calibrated, ECE 0.02-0.05).

Uninformative segments get flat emissions and are masked AFTER the forward-backward pass, exactly as the
validated research implementation does: they neither inform their neighbours nor receive a chord.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from chord_evidence import KAPPA, informativeness
from chord_vocabulary import BAND_HI, BAND_LO, K, QIDX, QUALITIES, QUALITY_NAMES, ROOT, ROWS, SET_OF, SETS

COSINE_TAU = 0.05            # acoustic temperature (dev MSE operating point)
BASS_BETA = 2.0              # bass log-likelihood weight (dev MSE operating point)
BASS_ROOT_P = 0.60           # P(bass = root | chord); never pure root (annotated root share 0.58-0.84)
BASS_NONCHORD_P = 0.02       # P(bass = a given non-chord interval)
P_STAY = 0.5                 # HMM self-transition probability (dev MSE operating point)
# A hypothesis enters the chord-identity spread when its weight is at least this; if none does (a diffuse
# distribution), the top-N interpretations are used and the segment is flagged `identity_diffuse`.
IDENTITY_MIN_WEIGHT = 0.1
IDENTITY_DIFFUSE_TOP_N = 5

TRANSITIONS_PATH = Path(__file__).with_name("axis1_transitions.json")
TRANSITIONS_VERSION = "1.0.0"

# _BLAS_NOTE: numpy with Apple Accelerate raises spurious divide/overflow/invalid warnings inside some
# matmuls whose results are finite (checked); those warnings are suppressed locally and the outputs are
# validated explicitly instead.


class Axis1ModelUnavailable(RuntimeError):
    """The frozen transition artifact is missing or fails its integrity check. Never replaced by uniform transitions."""


# ---------------------------------------------------------------- bass interval table


def bass_interval_table() -> np.ndarray:
    """(11 qualities, 12 intervals) P(observed bass interval | quality), the research `inversion` table."""
    T = np.zeros((len(QUALITY_NAMES), 12))
    for qi, q in enumerate(QUALITY_NAMES):
        tones = list(QUALITIES[q])
        T[qi] = BASS_NONCHORD_P
        T[qi, 0] = BASS_ROOT_P
        T[qi, tones[1:]] = (1 - BASS_ROOT_P - BASS_NONCHORD_P * (12 - len(tones))) / (len(tones) - 1)
        T[qi] /= T[qi].sum()
    return T


BASS_TABLE = bass_interval_table()
# (12 bass pitch classes, 132 interpretations): P(bass pitch class | interpretation)
_BASS_M = BASS_TABLE[QIDX[None, :], (np.arange(12)[:, None] - ROOT[None, :]) % 12]


# ---------------------------------------------------------------- transitions artifact


def _counts_digest(quality_order, counts, smoothing) -> str:
    blob = json.dumps({"quality_order": list(quality_order), "counts": counts, "smoothing": smoothing},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def switch_matrix(counts: np.ndarray, smoothing: float) -> np.ndarray:
    """(11, 12, 11) counts N[q_from, root interval, q_to] -> (132, 132) switch distribution, zero diagonal,
    rows summing to 1. Identical arithmetic to the research `interp_transitions`."""
    Cq = np.asarray(counts, dtype=float) + float(smoothing)
    A = Cq[QIDX[:, None], (ROOT[None, :] - ROOT[:, None]) % 12, QIDX[None, :]]
    np.fill_diagonal(A, 0)
    return A / A.sum(1, keepdims=True)


@lru_cache(maxsize=4)
def load_transitions(path: Optional[str] = None) -> np.ndarray:
    """Load and verify the frozen transition artifact. Raises Axis1ModelUnavailable on any problem."""
    p = Path(path) if path else TRANSITIONS_PATH
    try:
        art = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        raise Axis1ModelUnavailable(f"chord transition artifact unreadable: {p.name}") from e
    try:
        if art.get("version") != TRANSITIONS_VERSION:
            raise Axis1ModelUnavailable(f"chord transition artifact version {art.get('version')!r} != {TRANSITIONS_VERSION}")
        if list(art["quality_order"]) != QUALITY_NAMES or list(art["interval_order"]) != list(range(12)):
            raise Axis1ModelUnavailable("chord transition artifact quality/interval order does not match the vocabulary")
        counts = np.asarray(art["counts"])
        if counts.shape != (len(QUALITY_NAMES), 12, len(QUALITY_NAMES)) or np.any(counts < 0):
            raise Axis1ModelUnavailable("chord transition counts have the wrong shape or negative entries")
        if _counts_digest(art["quality_order"], art["counts"], art["smoothing"]) != art["counts_sha256"]:
            raise Axis1ModelUnavailable("chord transition artifact failed its integrity check")
        A = switch_matrix(counts, art["smoothing"])
    except (KeyError, TypeError) as e:
        raise Axis1ModelUnavailable("chord transition artifact is malformed") from e
    if not (np.all(np.isfinite(A)) and np.allclose(A.sum(1), 1.0)):
        raise Axis1ModelUnavailable("chord transition matrix is not a valid distribution")
    A.setflags(write=False)
    return A


def transitions_info(path: Optional[str] = None) -> Dict[str, Any]:
    art = json.loads((Path(path) if path else TRANSITIONS_PATH).read_text())
    return {"version": art["version"], "counts_sha256": art["counts_sha256"], "smoothing": art["smoothing"],
            "source": art.get("source", {}).get("dataset"), "n_changes": int(np.sum(art["counts"]))}


# ---------------------------------------------------------------- emissions


def cosine_scores(V: np.ndarray) -> np.ndarray:
    """(n, 12) segment chroma -> (n, 132) cosine similarity to each interpretation's template (0 for silence)."""
    V = np.asarray(V, dtype=float)
    with np.errstate(all="ignore"):            # silent segments divide by zero -> 0; see _BLAS_NOTE
        S = np.nan_to_num((V @ SETS.binary.T) / np.linalg.norm(V, axis=1)[:, None])
    return S[:, SET_OF]


def bass_loglik(b: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(n, 12) bass distribution, (n,) reliability -> (n, 132) log-likelihood ratio against a uniform bass.
    Exactly 0 for every interpretation where q = 0."""
    bt = q[:, None] * b + (1 - q[:, None]) / 12.0
    with np.errstate(all="ignore"):          # see _BLAS_NOTE
        out = np.log(12.0 * np.einsum("np,pi->ni", bt, _BASS_M))
    # Mathematically 0 where q = 0 (each column of _BASS_M sums to 1); floating point leaves +-4e-16 that
    # differs between interpretations. Make the neutrality exact (integration correction, <= 4.4e-16 logits).
    out[np.asarray(q) == 0] = 0.0
    return out


def forward_backward(L: np.ndarray, A_switch: np.ndarray, p_stay: np.ndarray) -> np.ndarray:
    """
    Posterior marginals of a chain with transition p[t] * I + (1 - p[t]) * A_switch.
    L (n, S) nonnegative emissions; p_stay (n,) self-transition into t (p_stay[0] unused); uniform start.
    """
    n, S = L.shape
    al = np.zeros_like(L)
    be = np.ones_like(L)
    if n == 0:
        return al
    a = L[0] / S
    al[0] = a / a.sum()
    with np.errstate(all="ignore"):            # see _BLAS_NOTE; finiteness is checked by the caller
        _forward_backward_loops(L, A_switch, p_stay, al, be)
    P = al * be
    return P / P.sum(1, keepdims=True)


def _forward_backward_loops(L, A_switch, p_stay, al, be) -> None:
    n = L.shape[0]
    for t in range(1, n):
        a = (p_stay[t] * al[t - 1] + (1 - p_stay[t]) * (al[t - 1] @ A_switch)) * L[t]
        al[t] = a / a.sum()
    for t in range(n - 2, -1, -1):
        x = L[t + 1] * be[t + 1]
        b = p_stay[t + 1] * x + (1 - p_stay[t + 1]) * (A_switch @ x)
        be[t] = b / b.sum()


# ---------------------------------------------------------------- inference


@dataclass
class ChordInference:
    """Per-segment chord inference. Rows of abstained segments are NaN in every weight / H array."""
    weights: np.ndarray          # (n, 132) interpretation weights (relative plausibilities, not probabilities)
    set_weights: np.ndarray      # (n, 112) sums over set-mates
    root_weights: np.ndarray     # (n, 12) root marginal
    H: np.ndarray                # (n, 12) expected tier of each sung pitch class
    band_lo: np.ndarray          # (n, 12) rule band (harshest reading), same weights
    band_hi: np.ndarray          # (n, 12) rule band (most generous reading)
    spread: np.ndarray           # (n, 12) chord-identity spread
    diffuse: np.ndarray          # (n,) spread taken over the top-N because no interpretation reached 0.1
    abstained: np.ndarray        # (n,) informativeness < KAPPA
    informativeness: np.ndarray  # (n,)
    cosine: np.ndarray           # (n, 132) acoustic score
    bass_ll: np.ndarray          # (n, 132) bass log-likelihood ratio (0 where q = 0)
    bass_b: np.ndarray           # (n, 12)
    bass_q: np.ndarray           # (n,)


def infer(V: np.ndarray, b: np.ndarray, q: np.ndarray, A_switch: Optional[np.ndarray] = None,
          silent: Optional[np.ndarray] = None) -> ChordInference:
    """V (n, 12) beat-segment chroma of `other`; b (n, 12), q (n,) aggregated bass evidence; `silent` (n,)
    segments with no accompaniment energy (abstain like uninformative chroma; axis1_chord.silent_segments)."""
    V = np.asarray(V, dtype=float)
    n = V.shape[0]
    A_switch = load_transitions() if A_switch is None else A_switch
    Ic = informativeness(V)
    A = cosine_scores(V)
    Bll = bass_loglik(np.asarray(b, float), np.asarray(q, float))
    g = A / COSINE_TAU + BASS_BETA * Bll
    abst = Ic < KAPPA
    if silent is not None:
        abst = abst | np.asarray(silent, dtype=bool)
    g = np.where(abst[:, None], 0.0, g)
    L = np.exp(g - g.max(1, keepdims=True)) if n else g
    W = forward_backward(L, A_switch, np.full(n, P_STAY))
    Ws = np.zeros((n, K))
    np.add.at(Ws.T, SET_OF, W.T)
    root = np.zeros((n, 12))
    np.add.at(root.T, ROOT, W.T)
    with np.errstate(all="ignore"):            # see _BLAS_NOTE
        H, lo, hi = W @ ROWS, W @ BAND_LO, W @ BAND_HI
    if not (np.all(np.isfinite(W)) and np.all(W >= 0) and np.allclose(W.sum(1), 1.0) and np.all(np.isfinite(H))):
        raise FloatingPointError("chord inference produced non-finite or unnormalized weights")
    spread = np.zeros((n, 12))
    diffuse = np.zeros(n, dtype=bool)
    for j in np.flatnonzero(~abst):
        strong = np.flatnonzero(W[j] >= IDENTITY_MIN_WEIGHT)
        if strong.size == 0:
            strong = np.argsort(-W[j], kind="stable")[:IDENTITY_DIFFUSE_TOP_N]
            diffuse[j] = True
        pts = ROWS[strong]
        spread[j] = pts.max(axis=0) - pts.min(axis=0)
    out = [W.copy(), Ws, root, H, lo, hi, spread]
    for a in out:
        a[abst] = np.nan
    return ChordInference(*out, diffuse, abst, Ic, A, Bll, np.asarray(b, float), np.asarray(q, float))
