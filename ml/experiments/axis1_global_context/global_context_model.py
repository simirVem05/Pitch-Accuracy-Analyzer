"""
Global / section harmonic context for local chord identification (experimental; not production).

Everything operates on beat-segment chroma (mean CENS between saved beats), exactly as
experiment 3. Experiment 2's vocabulary, templates and tiers and experiment 3's evidence
machinery are imported unmodified. See protocol.md for the rationale of every constant.

Core idea: a context prior gives each chord a penalty pen in [0, 1] at each beat, and is
applied as a shift of beta correlation units to the *baseline's own local quantities*
(excess fit in CHORD beats, Pearson fit in LOW_EVIDENCE beats). Status / evidence is always
local, so the prior can change a beat's top chord only where the local margin is < beta.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

# numpy 2.x on macOS Accelerate raises spurious "divide by zero / overflow / invalid value
# encountered in matmul" FP-flag warnings on finite inputs (experiment 3's module triggers them
# too). Results are verified finite and equal to experiment 3 where comparable; only this
# message is silenced.
warnings.filterwarnings("ignore", message=r".*encountered in matmul")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "axis1_chord_compatibility"))
sys.path.insert(0, str(HERE.parent / "axis1_hybrid_chroma_chords"))
import chord_model as M  # noqa: E402  (experiment 2, read-only reuse)
import hybrid_model as HM  # noqa: E402  (experiment 3, read-only reuse)

VOCAB = HM.VOCAB
K = VOCAB.K
TIERS = VOCAB.tier_values                      # (K, 12) T1 1, T2 2/3, T3 1/3, T4 0
GAMMA = 0.10                                   # experiment 3 post-hoc recommendation
KAPPA = 0.013909029140657012                   # experiment 3 results.json threshold_study.kappa
TAU = HM.POST_TAU                              # 0.02
TAU_KEY = 0.1                                  # experiment 2 selected_config.tau_key
R_NB = 2                                       # leave-neighbourhood-out radius (beats)
BETAS = (0.01, 0.02, 0.04)
W_SECTION = 16
N0_GLOBAL, N0_SECTION, N0_REP = 16.0, 8.0, 4.0
REP_OFFSETS = (-4, -3, 3, 4)
REP_MIN_SEP = 6                                # candidates need |j'-j| > 6 (context never touches j's neighbourhood)
REP_TOP = 8
CHORD, LOW, INSUFF = 0, 1, 2
STATUS_NAMES = {CHORD: "CHORD", LOW: "LOW_EVIDENCE", INSUFF: "INSUFFICIENT"}

# ------------------------------------------------------------------ scales and keys

MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10, 11)       # natural minor + raised 7th
SCALES = np.zeros((24, 12), dtype=bool)
for _t in range(12):
    SCALES[_t, [(_t + i) % 12 for i in MAJOR_SCALE]] = True
    SCALES[12 + _t, [(_t + i) % 12 for i in MINOR_SCALE]] = True
CHORD_MASK = np.zeros((K, 12), dtype=bool)
for _k, _s in enumerate(VOCAB.pitch_sets):
    CHORD_MASK[_k, list(_s)] = True
CHORD_SIZE = CHORD_MASK.sum(1)
OUT_FRAC = 1.0 - (SCALES.astype(float) @ CHORD_MASK.T.astype(float)) / CHORD_SIZE[None, :]   # (24, K)
KK_MAT = np.array([np.roll(M.KK[m], t) for m in ("major", "minor") for t in range(12)])     # (24, 12)
KEY_TIER_MAT = M.key_tier_matrix()                                                              # (24, 12)
QUALITY_OF = ["+".join(q) for q in VOCAB.qualities]


def is_diatonic(k: int, key: int) -> bool:
    return bool(OUT_FRAC[key, k] == 0.0)


def key_posteriors(profiles: np.ndarray, tau_key: float = TAU_KEY) -> np.ndarray:
    """(n, 12) profiles -> (n, 24) KK key posterior (same as chord_model.key_posterior, vectorized)."""
    P = np.asarray(profiles, dtype=float)
    Pc = P - P.mean(1, keepdims=True)
    Kc = KK_MAT - KK_MAT.mean(1, keepdims=True)
    den = np.linalg.norm(Pc, axis=1, keepdims=True) * np.linalg.norm(Kc, axis=1)[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 0, (Pc @ Kc.T) / np.where(den > 0, den, 1.0), 0.0)
    z = r / tau_key
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def roll_keys(post: np.ndarray, shift: int) -> np.ndarray:
    out = np.empty_like(post)
    for mode in (0, 1):
        out[:, mode * 12:(mode + 1) * 12] = np.roll(post[:, mode * 12:(mode + 1) * 12], shift, axis=1)
    return out


# ------------------------------------------------------------------ windows (leave-neighbourhood-out)


def _cs(A: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)], axis=0)


def window_sums(A: np.ndarray, R: int, W: Optional[int]) -> np.ndarray:
    """For each j: sum of A over the support. Global (W None): all beats except |j'-j|<=R.
    Section: R < |j'-j| <= W."""
    n = A.shape[0]
    cs = _cs(A)
    j = np.arange(n)
    a, b = np.maximum(j - R, 0), np.minimum(j + R, n - 1)
    nb = cs[b + 1] - cs[a] if R >= 0 else 0.0
    if W is None:
        return cs[n] - nb if R >= 0 else np.broadcast_to(cs[n], A.shape).copy()
    a2, b2 = np.maximum(j - W, 0), np.minimum(j + W, n - 1)
    return (cs[b2 + 1] - cs[a2]) - nb


# ------------------------------------------------------------------ local state (baseline M1)


@dataclass
class Local:
    v: np.ndarray        # (n, 12) segment chroma
    r: np.ndarray        # (n, K) Pearson fit
    c: np.ndarray        # (n, K) excess fit r - m
    Ic: np.ndarray       # (n,)
    status: np.ndarray   # (n,) CHORD / LOW / INSUFF
    S: np.ndarray        # (n, K) locally eligible
    margin: np.ndarray   # (n,) r_best - r_second (local fit margin, correlation units)


def local_state(v: np.ndarray) -> Local:
    ev = HM.evidence(v)
    c = ev.r - ev.m[:, None]
    S = c >= GAMMA
    has = S.any(1)
    status = np.where(has, CHORD, np.where(ev.Ic >= KAPPA, LOW, INSUFF))
    rs = np.sort(ev.r, axis=1)
    return Local(np.asarray(v, float), ev.r, c, ev.Ic, status, S, rs[:, -1] - rs[:, -2])


def chord_weights(L: Local, pen: Optional[np.ndarray] = None, beta: float = 0.0) -> np.ndarray:
    """(n, K) chord weights; NaN rows where INSUFFICIENT. pen broadcastable to (n, K)."""
    n = L.r.shape[0]
    P = np.zeros((n, K)) if pen is None or beta == 0.0 else np.broadcast_to(pen, (n, K))
    Wt = np.full((n, K), np.nan)
    ch = L.status == CHORD
    if ch.any():
        x = np.where(L.S[ch], np.maximum(L.c[ch] - beta * P[ch], 0.0), 0.0)
        Wt[ch] = x / np.clip(x.sum(1, keepdims=True), 1e-300, None)
    lo = L.status == LOW
    if lo.any():
        z = (L.r[lo] - beta * P[lo]) / TAU
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        Wt[lo] = e / e.sum(1, keepdims=True)
    return Wt


def H_of(Wt: np.ndarray) -> np.ndarray:
    return Wt @ TIERS          # NaN rows propagate


def top_of(Wt: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(Wt[:, 0])
    out = np.full(Wt.shape[0], -1)
    out[ok] = np.argmax(Wt[ok], axis=1)
    return out


# ------------------------------------------------------------------ priors -> penalties (n, K)


def _vocab_penalty(V: np.ndarray, n_conf: np.ndarray, N0: float) -> np.ndarray:
    tot = V.sum(1, keepdims=True)
    f = V / np.clip(tot, 1e-300, None)
    fmax = f.max(1, keepdims=True)
    pen = np.clip(np.log10(np.clip(fmax, 1e-6, None) / np.maximum(f, 1e-6)), 0.0, 1.0)
    rho = np.minimum(1.0, n_conf / N0)[:, None]
    return np.where(tot > 0, pen * rho, 0.0)


def base_chord_weights_for_vocab(L: Local, W0: np.ndarray) -> np.ndarray:
    """CHORD beats contribute their excess-fit weights; others contribute nothing."""
    return np.where((L.status == CHORD)[:, None], np.nan_to_num(W0), 0.0)


def pen_key(v: np.ndarray, dur: np.ndarray, R: int = R_NB, W: Optional[int] = None, shift: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    prof = window_sums(v * dur[:, None], R, W)
    post = key_posteriors(prof)
    if shift:
        post = roll_keys(post, shift)
    return post @ OUT_FRAC, post


def pen_vocab(Wc: np.ndarray, L: Local, R: int = R_NB, W: Optional[int] = None, N0: float = N0_GLOBAL) -> np.ndarray:
    V = window_sums(Wc, R, W)
    n_conf = window_sums((L.status == CHORD).astype(float)[:, None], R, W)[:, 0]
    return _vocab_penalty(V, n_conf, N0)


def pen_from_totals(Vtot: np.ndarray, n_conf: float, n: int, N0: float = N0_GLOBAL) -> np.ndarray:
    return np.broadcast_to(_vocab_penalty(Vtot[None, :], np.array([n_conf]), N0), (n, K)).copy()


def pen_repetition(v: np.ndarray, Wc: np.ndarray, L: Local) -> np.ndarray:
    n = v.shape[0]
    ctx = np.zeros((n, 12 * len(REP_OFFSETS)))
    for i, o in enumerate(REP_OFFSETS):
        src = np.arange(n) + o
        ok = (src >= 0) & (src < n)
        ctx[ok, 12 * i:12 * (i + 1)] = v[src[ok]]
    nr = np.linalg.norm(ctx, axis=1, keepdims=True)
    ctx = ctx / np.clip(nr, 1e-12, None)
    sim = ctx @ ctx.T
    jj = np.arange(n)
    bad = (np.abs(jj[:, None] - jj[None, :]) <= REP_MIN_SEP) | (L.status != CHORD)[None, :]
    sim = np.where(bad, -np.inf, sim)
    k = min(REP_TOP, n)
    idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    s = np.take_along_axis(sim, idx, axis=1)
    valid = np.isfinite(s)
    w = np.where(valid, np.maximum(s, 0.0), 0.0)
    V = np.einsum("nm,nmk->nk", w, Wc[idx])
    return _vocab_penalty(V, valid.sum(1).astype(float), N0_REP)


def pen_quality(qfreq: Dict[str, float], n: int) -> np.ndarray:
    f = np.array([qfreq.get(q, 0.0) for q in QUALITY_OF])
    tot = f.sum()
    if tot <= 0:
        return np.zeros((n, K))
    f = f / tot
    pen = np.clip(np.log10(f.max() / np.maximum(f, 1e-6)), 0.0, 1.0)
    return np.broadcast_to(pen, (n, K)).copy()


# ------------------------------------------------------------------ chord-free interval kernels (M5)

HURON_IC = {1: -1.428, 2: -0.582, 3: 0.594, 4: 0.386, 5: 1.240, 6: -0.453}


def _kernel_from_ic(ic: Dict[int, float], unison: float) -> np.ndarray:
    k = np.zeros(12)
    for i in range(12):
        d = min(i, 12 - i)
        k[i] = unison if d == 0 else ic[d]
    return k


K_HURON = _kernel_from_ic(HURON_IC, unison=1.240)
_ii = np.arange(12)
K_TONNETZ = np.cos(7 * np.pi * _ii / 6) + np.cos(3 * np.pi * _ii / 2) + 0.25 * np.cos(2 * np.pi * _ii / 3)
# check: Tonnetz dot product phi(p).phi(q) equals this kernel at (p - q)
_phi = np.stack([np.sin(_ii * 7 * np.pi / 6), np.cos(_ii * 7 * np.pi / 6), np.sin(_ii * 3 * np.pi / 2), np.cos(_ii * 3 * np.pi / 2),
                 0.5 * np.sin(_ii * 2 * np.pi / 3), 0.5 * np.cos(_ii * 2 * np.pi / 3)], axis=1)
assert np.allclose(_phi @ _phi.T, K_TONNETZ[(_ii[:, None] - _ii[None, :]) % 12])
KERNELS = {"interval_huron": K_HURON, "tonnetz": K_TONNETZ}


def kernel_raw(v: np.ndarray, kern: np.ndarray) -> np.ndarray:
    """S[j, p] = sum_q vhat[j, q] * kern[(p - q) % 12], vhat L1-normalized."""
    vh = v / np.clip(v.sum(1, keepdims=True), 1e-300, None)
    C = kern[(_ii[None, :] - _ii[:, None]) % 12]          # C[q, p] = kern[(p - q) % 12]
    return vh @ C


def kernel_H(v: np.ndarray, kern: np.ndarray, ab: Tuple[float, float], Ic: np.ndarray) -> np.ndarray:
    a, b = ab
    H = np.clip(a * kernel_raw(v, kern) + b, 0.0, 1.0)
    return np.where((Ic >= KAPPA)[:, None], H, np.nan)


def fit_affine(S: np.ndarray, T: np.ndarray) -> Tuple[float, float]:
    x, y = S.ravel(), T.ravel()
    A = np.stack([x, np.ones_like(x)], axis=1)
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(a), float(b)


# ------------------------------------------------------------------ sparse non-negative template fitting (M6)

DICT = np.concatenate([VOCAB.binary.T, np.eye(12)], axis=1)          # (12, K + 12)
GRAM = DICT.T @ DICT
LIP = float(np.linalg.eigvalsh(GRAM).max())


def nnls_codes(v: np.ndarray, lam: float, pf_single: float, iters: int = 400) -> np.ndarray:
    """Batch FISTA for min 0.5||vhat - D a||^2 + lam * pf . a, a >= 0. Returns (n, K + 12)."""
    vh = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)
    pf = np.concatenate([np.ones(K), np.full(12, pf_single)])
    b = vh @ DICT
    step = 1.0 / LIP
    a = np.zeros((v.shape[0], K + 12))
    y, t = a.copy(), 1.0
    thr = step * lam * pf[None, :]
    for _ in range(iters):
        a_new = np.maximum(y - step * (y @ GRAM - b) - thr, 0.0)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = a_new + ((t - 1.0) / t_new) * (a_new - a)
        a, t = a_new, t_new
    return a


def nnls_weights(L: Local, codes: np.ndarray, W0: np.ndarray) -> np.ndarray:
    ch = codes[:, :K]
    s = ch.sum(1, keepdims=True)
    Wt = np.where(s > 0, ch / np.clip(s, 1e-300, None), W0)
    return np.where((L.status == INSUFF)[:, None], np.nan, Wt)


# ------------------------------------------------------------------ metrics helpers


def tier_concordance(H: np.ndarray, T: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """(n, 12) H vs (n, 12) truth tier values -> (n,) share of differently-tiered pairs ordered correctly (ties 1/2)."""
    dT = T[:, :, None] - T[:, None, :]
    dH = H[:, :, None] - H[:, None, :]
    pair = dT > tol
    sc = np.where(dH > tol, 1.0, np.where(np.abs(dH) <= tol, 0.5, 0.0))
    num = np.where(pair, sc, 0.0).sum((1, 2))
    den = pair.sum((1, 2))
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def entropy_bits(Wt: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(np.where(Wt > 0, Wt * np.log2(Wt), 0.0), axis=1)


def rowcorr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    Ac, Bc = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    den = np.linalg.norm(Ac, axis=1) * np.linalg.norm(Bc, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (Ac * Bc).sum(1) / np.where(den > 0, den, 1.0), np.nan)
