"""
Candidate chord-inference methods over the production 112-set vocabulary (research only).

Every method maps segment observations to a score matrix S (n, K) over the 112 pitch-class sets; weights are
softmax(S / tau) unless stated. Production itself (`production_weights`) is the frozen axis1_chord code.

Nothing here reads the vocal.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

import common as C

AX, VOCAB, K = C.AX, C.VOCAB, C.K
BIN = VOCAB.binary                                   # (K, 12) unit-norm binary templates
QUALS = list(AX.QUALITIES)
# interpretations (quality index, root) of every set; merged sets (sus2/sus4, aug) have several
INTERP = [[(QUALS.index(q), r) for q, r in VOCAB.members[k]] for k in range(K)]
FAMILY_OF_QUALITY = {"maj": "maj", "dom7": "maj", "maj7": "maj", "min": "min", "min7": "min", "dim": "dim",
                     "hdim7": "dim", "aug": "aug", "sus2": "sus", "sus4": "sus", "power": "power"}
SET_FAMILIES = [{FAMILY_OF_QUALITY[q] for q, _ in VOCAB.members[k]} for k in range(K)]
SET_PCS = [frozenset(np.flatnonzero(BIN[k] > 0)) for k in range(K)]


def rot(v: np.ndarray, r: int) -> np.ndarray:
    """values indexed by interval above root r -> absolute pitch classes."""
    return np.roll(v, r, axis=-1)


# ---------------------------------------------------------------- production

def production_state(V: np.ndarray):
    return AX.segment_state(V)


def production_weights(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    st = AX.segment_state(V)
    return st.weights, st.status


# ---------------------------------------------------------------- template scores

def pearson(V: np.ndarray) -> np.ndarray:
    Vc = V - V.mean(axis=1, keepdims=True)
    Tc = BIN - BIN.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num((Vc @ Tc.T) / (np.linalg.norm(Vc, axis=1)[:, None] * np.linalg.norm(Tc, axis=1)[None]))


def cosine(V: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num((V @ BIN.T) / np.linalg.norm(V, axis=1)[:, None])


def harmonic_templates(decay: float = 0.6, n_harm: int = 4) -> np.ndarray:
    """Chord templates including the pitch classes of each tone's first harmonics (Gomez 2006-style)."""
    T = np.zeros((K, 12))
    for k in range(K):
        for p in SET_PCS[k]:
            for h, iv in enumerate([0, 0, 7, 0, 4][:n_harm]):      # harmonics 1-5: unison, octave, 12th, 2 oct, 17th
                T[k, (p + iv) % 12] += decay ** h
    return T / np.linalg.norm(T, axis=1, keepdims=True)


def pearson_templates(V: np.ndarray, T: np.ndarray) -> np.ndarray:
    Vc = V - V.mean(axis=1, keepdims=True)
    Tc = T - T.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num((Vc @ Tc.T) / (np.linalg.norm(Vc, axis=1)[:, None] * np.linalg.norm(Tc, axis=1)[None]))


# ---------------------------------------------------------------- learned (data-derived) templates

def normalize(V: np.ndarray, how: str = "max") -> np.ndarray:
    V = np.clip(V, 0, None)
    if how == "max":
        d = V.max(axis=1, keepdims=True)
    elif how == "l1":
        d = V.sum(axis=1, keepdims=True)
    else:
        d = np.linalg.norm(V, axis=1, keepdims=True)
    return V / np.clip(d, 1e-9, None)


def fit_quality_profiles(V: np.ndarray, roots: np.ndarray, quals: np.ndarray, w: np.ndarray, how: str = "max"):
    """Mean and variance of root-relative normalized chroma per frozen quality (rotation-invariant)."""
    X = normalize(V, how)
    mu = np.zeros((len(QUALS), 12))
    var = np.zeros((len(QUALS), 12))
    n = np.zeros(len(QUALS))
    for qi in range(len(QUALS)):
        m = quals == qi
        if not m.any():
            mu[qi] = rot(np.isin(np.arange(12), AX.QUALITIES[QUALS[qi]]).astype(float), 0)
            var[qi] = 0.1
            continue
        R = np.stack([np.roll(X[j], -roots[j]) for j in np.flatnonzero(m)])
        ww = w[m] / w[m].sum()
        mu[qi] = (R * ww[:, None]).sum(0)
        var[qi] = ((R - mu[qi]) ** 2 * ww[:, None]).sum(0) + 1e-3
        n[qi] = m.sum()
    return {"mu": mu, "var": var, "n": n, "how": how}


def learned_template_matrix(prof) -> np.ndarray:
    """(K, 12) templates: mean over each set's interpretations of the rotated quality mean profile."""
    T = np.zeros((K, 12))
    for k in range(K):
        T[k] = np.mean([rot(prof["mu"][qi], r) for qi, r in INTERP[k]], axis=0)
    return T


def gaussian_scores(V: np.ndarray, prof) -> np.ndarray:
    """Diagonal-Gaussian log-likelihood per set (log-sum-exp over its interpretations), rotation-invariant."""
    X = normalize(V, prof["how"])
    S = np.full((V.shape[0], K), -np.inf)
    for k in range(K):
        ll = []
        for qi, r in INTERP[k]:
            mu, var = rot(prof["mu"][qi], r), rot(prof["var"][qi], r)
            ll.append(-0.5 * (((X - mu) ** 2) / var).sum(1) - 0.5 * np.log(var).sum())
        ll = np.stack(ll)
        S[:, k] = ll.max(0) + np.log(np.exp(ll - ll.max(0)).sum(0))
    return S


# ---------------------------------------------------------------- weights

def softmax(S: np.ndarray, tau: float) -> np.ndarray:
    Z = S / tau
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def gated_weights(V: np.ndarray, tau_low: float = AX.TAU, gamma: float = AX.GAMMA, kappa: float = AX.KAPPA):
    """Production structure with adjustable parameters (excess-fit shares if any chord passes gamma, else softmax)."""
    r, m, Ic = AX.chord_evidence(V)
    c = r - m[:, None]
    S = c >= gamma
    has = S.any(1)
    W = np.full(r.shape, np.nan)
    if has.any():
        x = np.where(S[has], np.maximum(c[has], 0), 0)
        W[has] = x / x.sum(1, keepdims=True)
    lo = (~has) & (Ic >= kappa)
    if lo.any():
        W[lo] = softmax(r[lo], tau_low)
    status = np.where(has, "CHORD", np.where(Ic >= kappa, "LOW_EVIDENCE", "INSUFFICIENT")).astype(object)
    return W, status, {"r": r, "m": m, "c": c, "Ic": Ic}


# ---------------------------------------------------------------- context: bass

def bass_root_score(Bs: np.ndarray, mode: str = "root") -> np.ndarray:
    """log bass support per set: 'root' = max over the set's roots of the normalized bass chroma at the root;
    'tone' = max over the set's chord tones (allows inversions)."""
    Bn = np.clip(Bs, 0, None)
    Bn = Bn / np.clip(Bn.sum(1, keepdims=True), 1e-9, None)
    out = np.zeros((Bs.shape[0], K))
    for k in range(K):
        idx = C.ROOTS_OF_SET[k] if mode == "root" else sorted(SET_PCS[k])
        out[:, k] = np.log(Bn[:, idx].max(1) + 1e-3)
    return out


# ---------------------------------------------------------------- context: temporal (HMM marginals)

def transition_matrix(p_stay: float, A_switch: Optional[np.ndarray] = None) -> np.ndarray:
    if A_switch is None:
        A = np.full((K, K), (1 - p_stay) / (K - 1))
        np.fill_diagonal(A, p_stay)
        return A
    A = A_switch.copy()
    np.fill_diagonal(A, 0)
    A = A / np.clip(A.sum(1, keepdims=True), 1e-12, None) * (1 - p_stay)
    np.fill_diagonal(A, p_stay)
    return A


def forward_backward(L: np.ndarray, A: np.ndarray, prior: Optional[np.ndarray] = None) -> np.ndarray:
    """L (n, K) emission likelihoods (any positive scale), A (K, K) -> (n, K) posterior marginals."""
    n = L.shape[0]
    pi = np.full(K, 1 / K) if prior is None else prior
    al = np.zeros((n, K)); be = np.ones((n, K))
    a = pi * L[0]; al[0] = a / a.sum()
    for t in range(1, n):
        a = (al[t - 1] @ A) * L[t]
        al[t] = a / a.sum()
    for t in range(n - 2, -1, -1):
        b = A @ (L[t + 1] * be[t + 1])
        be[t] = b / b.sum()
    P = al * be
    return P / P.sum(1, keepdims=True)


def relative_transition_counts(seqs: Sequence[np.ndarray], smoothing: float = 1.0) -> np.ndarray:
    """Learned switch structure: counts of (quality_from, interval, quality_to) over chord changes,
    expanded to a (K, K) matrix (rotation-invariant)."""
    nq = len(QUALS)
    Cq = np.full((nq, 12, nq), smoothing)
    for s in seqs:
        for a, b in zip(s[:-1], s[1:]):
            if a < 0 or b < 0 or a == b:
                continue
            qa, ra = INTERP[a][0]
            qb, rb = INTERP[b][0]
            Cq[qa, (rb - ra) % 12, qb] += 1
    A = np.zeros((K, K))
    for i in range(K):
        qa, ra = INTERP[i][0]
        for j in range(K):
            qb, rb = INTERP[j][0]
            A[i, j] = Cq[qa, (rb - ra) % 12, qb]
    return A


# ---------------------------------------------------------------- context: tonal (soft key prior)

KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])   # Krumhansl & Kessler 1982
KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def key_posterior(Vsong: np.ndarray, tau: float = 0.05) -> np.ndarray:
    """(24,) soft key distribution from the whole-song mean accompaniment chroma (Krumhansl-Schmuckler correlation)."""
    m = Vsong.mean(0)
    r = np.array([np.corrcoef(m, np.roll(KK_MAJ, k))[0, 1] for k in range(12)] +
                 [np.corrcoef(m, np.roll(KK_MIN, k))[0, 1] for k in range(12)])
    r = np.nan_to_num(r)
    e = np.exp((r - r.max()) / tau)
    return e / e.sum()


def chord_given_key_table(seqs_with_keys, smoothing: float = 0.5) -> np.ndarray:
    """P(set relative to key | mode): (2 modes, K) learned from (set index, tonic, mode) triples; rotation-invariant."""
    T = np.full((2, 12, len(QUALS)), smoothing)
    for k_set, tonic, mode in seqs_with_keys:
        if k_set < 0:
            continue
        q, r = INTERP[k_set][0]
        T[mode, (r - tonic) % 12, q] += 1
    return T / T.sum(axis=(1, 2), keepdims=True)


def key_prior_scores(P_key: np.ndarray, table: np.ndarray) -> np.ndarray:
    """(K,) log prior: sum over 24 keys of P(key) * P(chord | key)."""
    pr = np.zeros(K)
    for key in range(24):
        mode, tonic = divmod(key, 12)
        for k in range(K):
            q, r = INTERP[k][0]
            pr[k] += P_key[key] * table[mode, (r - tonic) % 12, q]
    return np.log(pr + 1e-12)


# ---------------------------------------------------------------- context: repetition

def repetition_smooth(S: np.ndarray, V: np.ndarray, k_nn: int = 8, ctx: int = 2, exclude: int = 2, alpha: float = 0.5) -> np.ndarray:
    """S + alpha * mean of S over the k most similar segments (stacked +-ctx chroma), excluding |i-j| <= exclude."""
    n = V.shape[0]
    Xn = normalize(V, "l2")
    pad = np.pad(Xn, ((ctx, ctx), (0, 0)), mode="edge")
    F = np.concatenate([pad[i:i + n] for i in range(2 * ctx + 1)], axis=1)
    F = F / np.clip(np.linalg.norm(F, axis=1, keepdims=True), 1e-9, None)
    Sim = F @ F.T
    for d in range(-exclude, exclude + 1):
        idx = np.arange(max(0, -d), min(n, n - d))
        Sim[idx, idx + d] = -np.inf
    nn = np.argsort(-Sim, axis=1)[:, :k_nn]
    return S + alpha * S[nn].mean(1)


# ---------------------------------------------------------------- context: neighbour chroma smoothing

def neighbour_smooth(V: np.ndarray, weights: Sequence[float]) -> np.ndarray:
    """V'_i = sum_d w_d V_{i+d}, symmetric weights (w_0, w_1, ...), edge-padded."""
    w = np.array(list(weights[::-1][:-1]) + list(weights))
    h = len(weights) - 1
    pad = np.pad(V, ((h, h), (0, 0)), mode="edge")
    return sum(w[i] * pad[i:i + V.shape[0]] for i in range(len(w))) / w.sum()
