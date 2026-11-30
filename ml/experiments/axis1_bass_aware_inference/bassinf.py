"""
Bass-aware chord inference over root-and-quality interpretations (research only; no vocal input).

States: the 132 interpretations (11 frozen qualities x 12 roots). Interpretation i belongs to pitch-class set k(i) of
the production 112-set vocabulary; its compatibility row is its OWN Table B row (production uses the mean over a
set's interpretations; the two coincide except for the merged sus2/sus4 and augmented sets).

Per beat segment t:
  acoustic   A_t(i) = cosine(v_t, binary template of set k(i))              (identical for set-mates)
  bass       b_t    = per-beat bass pitch-class distribution; q_t in [0,1] its reliability
             b~_t   = q_t b_t + (1 - q_t) / 12                               (unreliable or absent -> uniform)
             B_t(i) = log( 12 * sum_iv b~_t[(r_i + iv) % 12] * P(iv | quality_i) )   = 0 when b~ is uniform
             P tables: root (rho at the root), tones (uniform on chord tones), empirical (learned P(iv | q))
  logits     g_t(i) = A_t(i) / tau + beta * B_t(i)
  temporal   forward-backward marginals; A(i->j) = p_t on the diagonal, (1 - p_t) * T(q_i, r_j - r_i, q_j) normalised;
             p_t = p_stay, or bass-informed: p_t = p_stay * (1 - kappa * d_t), d_t = bass change between t-1 and t
  weights    w_t(i) = posterior marginals (or softmax(g_t) without HMM); set weights = sums over interpretations
  compat     H_t = sum_i w_t(i) * row_i
Silent / uninformative segments (chroma informativeness < kappa_ic) are abstained AFTER the forward-backward pass and
their emissions are made flat, so the chain cannot manufacture confidence there.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

import cb

C, AX = cb.C, cb.AX
QUALS = cb.QUALS
INTERPS = [(q, r) for q in QUALS for r in range(12)]                      # 132
NI = len(INTERPS)
SET_OF = np.array([C.SET_INDEX[frozenset((r + iv) % 12 for iv in AX.QUALITIES[q])] for q, r in INTERPS])
ROWS = np.array([AX._rotate(AX.TIER_VALUES[np.array(AX.TABLE_B[q])], r) for q, r in INTERPS])   # (132, 12)
ROOT = np.array([r for _, r in INTERPS])
QIDX = np.array([QUALS.index(q) for q, _ in INTERPS])
BIN = C.VOCAB.binary                                                       # (112, 12) unit norm
SET_TO_INTERPS = [np.flatnonzero(SET_OF == k) for k in range(C.K)]


def cosine_sets(V):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num((V @ BIN.T) / np.linalg.norm(V, axis=1)[:, None])


def p_table(kind: str, learned: Optional[Dict[str, list]] = None, rho: float = 0.7, eps: float = 0.02) -> np.ndarray:
    """(11 qualities, 12 intervals) bass-interval distributions."""
    T = np.zeros((len(QUALS), 12))
    for qi, q in enumerate(QUALS):
        tones = list(AX.QUALITIES[q])
        if kind == "root":
            T[qi] = (1 - rho) / 11; T[qi, 0] = rho
        elif kind == "tones":
            T[qi] = eps; T[qi, tones] = (1 - eps * (12 - len(tones))) / len(tones)
        elif kind == "inversion":           # root-weighted chord tones: root rho, other tones share the rest, eps elsewhere
            T[qi] = eps; T[qi, 0] = rho; T[qi, tones[1:]] = (1 - rho - eps * (12 - len(tones))) / (len(tones) - 1)
        elif kind == "empirical":
            v = np.asarray(learned.get(q, learned.get("maj")), float) + eps
            T[qi] = v / v.sum()
        else:
            raise ValueError(kind)
        T[qi] /= T[qi].sum()
    return T


def bass_scores(b: np.ndarray, q: np.ndarray, T: np.ndarray) -> np.ndarray:
    """(n,12) bass distributions, (n,) reliability -> (n, 132) log-likelihood ratios vs uniform."""
    bt = q[:, None] * b + (1 - q[:, None]) / 12.0
    # for interp i: sum_pc bt[pc] * T[q_i, (pc - r_i) % 12]
    M = T[QIDX[None, :], (np.arange(12)[:, None] - ROOT[None, :]) % 12]        # (12, 132)
    with np.errstate(all="ignore"):          # spurious BLAS warnings on this platform; values are finite (checked)
        out = np.log(12.0 * np.einsum("np,pi->ni", bt, M))
    return out


def interp_transitions(seqs, smoothing=1.0) -> np.ndarray:
    """Rotation-invariant counts (q_from, interval, q_to) over reference interpretation changes -> (132,132) switch matrix."""
    nq = len(QUALS)
    Cq = np.full((nq, 12, nq), smoothing)
    for s in seqs:
        for a, b in zip(s[:-1], s[1:]):
            if a < 0 or b < 0 or a == b:
                continue
            Cq[QIDX[a], (ROOT[b] - ROOT[a]) % 12, QIDX[b]] += 1
    A = Cq[QIDX[:, None], (ROOT[None, :] - ROOT[:, None]) % 12, QIDX[None, :]]
    np.fill_diagonal(A, 0)
    return A / A.sum(1, keepdims=True)


def forward_backward_tv(L: np.ndarray, Asw: Optional[np.ndarray], p: np.ndarray) -> np.ndarray:
    """L (n, NI) emissions; Asw (NI, NI) switch distribution (rows sum to 1, zero diagonal) or None = uniform;
    p (n,) self-transition probability for the step INTO t (p[0] unused)."""
    n = L.shape[0]
    if Asw is None:
        Asw = (np.ones((NI, NI)) - np.eye(NI)) / (NI - 1)
    al = np.zeros_like(L); be = np.ones_like(L)
    a = L[0] / NI; al[0] = a / a.sum()
    for t in range(1, n):
        a = (p[t] * al[t - 1] + (1 - p[t]) * (al[t - 1] @ Asw)) * L[t]
        al[t] = a / a.sum()
    for t in range(n - 2, -1, -1):
        x = L[t + 1] * be[t + 1]
        b = p[t + 1] * x + (1 - p[t + 1]) * (Asw @ x)
        be[t] = b / b.sum()
    P = al * be
    return P / P.sum(1, keepdims=True)


def emissions(V: np.ndarray, cfg: Dict, fit: Dict, b=None, q=None, Ic=None):
    """-> logits g (n,132), abstention mask (n,), self-transition probabilities p (n,) or None."""
    n = V.shape[0]
    A = cosine_sets(V)[:, SET_OF]                                   # (n,132)
    g = A / cfg["tau"]
    use_bass = bool(cfg.get("beta")) and b is not None
    if use_bass:
        tn = cfg.get("bass_table", "empirical")
        bk = cfg.get("bass", {})
        T = fit["p_tables"].get(f"{tn}|{bk.get('extractor')}|{bk.get('agg')}|{bk.get('thr')}", fit["p_tables"].get(tn))
        bs = bass_scores(b, q, T)
        if cfg.get("bass_form") == "linear":          # additive evidence: 12 * sum b~ P - 1 instead of its log
            bs = np.exp(bs) - 1.0
        g = g + cfg["beta"] * bs
    if cfg.get("sets_only"):                                        # set-level: collapse set-mates by log-mean-exp
        G = np.full((n, C.K), -np.inf)
        for k, idx in enumerate(SET_TO_INTERPS):
            m = g[:, idx].max(1)
            G[:, k] = m + np.log(np.exp(g[:, idx] - m[:, None]).sum(1)) - np.log(len(idx))
        g = G[:, SET_OF]                                            # set-mates share the set score
    abst = (Ic < AX.KAPPA) if Ic is not None else np.zeros(n, bool)
    g = np.where(abst[:, None], 0.0, g)                             # flat emissions where uninformative
    p = None
    if cfg.get("p_stay"):
        p = np.full(n, float(cfg["p_stay"]))
        if cfg.get("bass_kappa") and use_bass:
            bt = q[:, None] * b + (1 - q[:, None]) / 12.0
            d = np.r_[0.0, 0.5 * np.abs(np.diff(bt, axis=0)).sum(1)]
            p = np.clip(cfg["p_stay"] * (1 - cfg["bass_kappa"] * d), 0.0, 0.999)
    return g, abst, p


def finalize(Wi: np.ndarray, abst: np.ndarray, cfg: Dict) -> Dict[str, np.ndarray]:
    n = len(Wi)
    Ws = np.zeros((n, C.K))
    np.add.at(Ws.T, SET_OF, Wi.T)
    if cfg.get("sets_only"):
        H = Ws @ C.VOCAB.tiers                                      # set-level compatibility exactly as production
    else:
        H = Wi @ ROWS
    Wi, Ws, H = Wi.copy(), Ws.copy(), H.copy()
    Wi[abst] = np.nan; Ws[abst] = np.nan; H[abst] = np.nan
    return {"Wi": Wi, "Ws": Ws, "H": H}


def softmax_rows(g):
    z = np.exp(g - g.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def infer(V: np.ndarray, cfg: Dict, fit: Dict, b: Optional[np.ndarray] = None, q: Optional[np.ndarray] = None,
          Ic: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Returns interpretation weights Wi (n,132), set weights Ws (n,112), compat H (n,12). NaN rows = abstained."""
    g, abst, p = emissions(V, cfg, fit, b, q, Ic)
    if p is not None:
        L = np.exp(g - g.max(1, keepdims=True))
        Wi = forward_backward_tv(L, fit["A_interp"] if cfg.get("learned") else None, p)
    else:
        Wi = softmax_rows(g)
    return finalize(Wi, abst, cfg)


def forward_backward_batch(Ls, Asw, ps):
    """Exact batched forward-backward over several sequences (padding with flat emissions after each end)."""
    S, T = len(Ls), max(len(L) for L in Ls)
    if Asw is None:
        Asw = (np.ones((NI, NI)) - np.eye(NI)) / (NI - 1)
    L = np.ones((S, T, NI)); P = np.ones((S, T))
    for i, (l, p) in enumerate(zip(Ls, ps)):
        L[i, :len(l)] = l; P[i, :len(l)] = p
    al = np.zeros((S, T, NI)); be = np.ones((S, T, NI))
    a = L[:, 0] / NI; al[:, 0] = a / a.sum(1, keepdims=True)
    for t in range(1, T):
        pt = P[:, t:t + 1]
        a = (pt * al[:, t - 1] + (1 - pt) * (al[:, t - 1] @ Asw)) * L[:, t]
        al[:, t] = a / a.sum(1, keepdims=True)
    for t in range(T - 2, -1, -1):
        x = L[:, t + 1] * be[:, t + 1]
        pt = P[:, t + 1:t + 2]
        b = pt * x + (1 - pt) * (x @ Asw.T)
        be[:, t] = b / b.sum(1, keepdims=True)
    post = al * be
    post /= post.sum(2, keepdims=True)
    return [post[i, :len(l)] for i, l in enumerate(Ls)]


def production(V: np.ndarray) -> Dict[str, np.ndarray]:
    st = AX.segment_state(V)
    W = st.weights
    H = np.nan_to_num(W) @ C.VOCAB.tiers
    H[np.isnan(W[:, 0])] = np.nan
    # interpretation weights: split each set's weight evenly over its interpretations (production has no root choice)
    Wi = np.zeros((len(V), NI))
    for k, idx in enumerate(SET_TO_INTERPS):
        Wi[:, idx] = np.nan_to_num(W[:, [k]]) / len(idx)
    Wi[np.isnan(W[:, 0])] = np.nan
    return {"Wi": Wi, "Ws": W, "H": H, "status": st.status, "Ic": st.Ic}
