"""
Dataset-agnostic evaluation harness (research only).

A song is a dict: V (n,12) segment chroma, B (n,12) or None bass chroma, dur (n,), refs (evalm.prepare_refs), and
optionally purity, tonic. `fit_components(dev)` learns, from DEV references only: rotation-invariant quality
profiles (learned templates), root-motion/quality transition counts, and a chord-given-tonic table.

Configurations (dicts):
  score      prod | gated | pearson | cosine | harm | learned
  tau        acoustic temperature (logits = score / tau); gated: low-evidence softmax temperature
  smooth     neighbour-chroma weights, e.g. (1, 0.5)
  bass_beta  bass log-support weight (logit units), bass_mode root | tone
  key_lambda soft key-prior weight (logit units)
  rep_alpha  repetition smoothing weight
  hmm_pstay  forward-backward marginals with self-transition probability; hmm_learned uses dev transitions
Two operating points per candidate: OP-NLL (parameters chosen by dev NLL of the reference chord) and OP-MAE
(chosen by dev compatibility-vector MAE).
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Optional

import numpy as np

import common as C
import evalm as E
import recog as R

HARM_T = R.harmonic_templates()
NOTONIC = None


def fit_components(dev: List[Dict]) -> Dict:
    Vs, roots, quals, ws, seqs, krows = [], [], [], [], [], []
    for s in dev:
        r = s["refs"]
        pur = s.get("purity", np.ones(len(s["dur"])))
        m = r["supported"] & (pur >= 0.8) & (s["V"].sum(1) > 0)
        Vs.append(s["V"][m]); roots.append(r["root"][m]); quals.append(r["qual"][m]); ws.append(s["dur"][m])
        seqs.append(np.where(r["supported"], r["kset"], -1))
        if s.get("tonic") is not None:
            krows += [(int(k), s["tonic"], 0) for k, sup in zip(r["kset"], r["supported"]) if sup and k >= 0]
    prof = R.fit_quality_profiles(np.concatenate(Vs), np.concatenate(roots), np.concatenate(quals), np.concatenate(ws), how="max")
    # placebo: song-independent chord-quality frequency (duration-weighted dev references), rotation-invariant
    qf = np.full(len(R.QUALS), 0.5)
    for q, w in zip(np.concatenate(quals), np.concatenate(ws)):
        qf[q] += w
    qf = qf / qf.sum()
    qual_logp = np.array([np.log(np.mean([qf[qi] for qi, _ in R.INTERP[k]])) for k in range(C.K)])
    return {"profile": prof, "qual_logp": qual_logp, "learned_T": R.learned_template_matrix(prof), "A_switch": R.relative_transition_counts(seqs),
            "key_table": R.chord_given_key_table(krows) if krows else None, "profile_counts": prof["n"].tolist()}


def raw_scores(V: np.ndarray, score: str, fit: Dict) -> np.ndarray:
    if score in ("pearson",):
        return R.pearson(V)
    if score == "cosine":
        return R.cosine(V)
    if score == "harm":
        return R.pearson_templates(V, HARM_T)
    if score == "learned":
        return R.pearson_templates(V, fit["learned_T"])
    raise ValueError(score)


class Pre:
    """Per-song cache of everything a configuration needs."""

    def __init__(self, song: Dict, fit: Dict):
        self.s, self.fit, self.cache = song, fit, {}

    def V(self, smooth, fill=None):
        key = ("V", tuple(smooth or ()), tuple(fill or ()))
        if key not in self.cache:
            V = R.neighbour_smooth(self.s["V"], smooth) if smooth else self.s["V"]
            if fill:
                # context fill: add beta * (L1-normalized mean chroma over +-w segments, excluding the segment itself),
                # so a tone that is weak here but present nearby (e.g. the third of the same chord) gains evidence
                w, beta = fill
                Vn = V / np.clip(V.sum(1, keepdims=True), 1e-12, None)
                cs = np.concatenate([np.zeros((1, 12)), np.cumsum(Vn, 0)])
                n = len(V)
                lo, hi = np.clip(np.arange(n) - w, 0, n), np.clip(np.arange(n) + w + 1, 0, n)
                ctx = (cs[hi] - cs[lo] - Vn) / np.clip((hi - lo - 1)[:, None], 1, None)
                V = Vn + beta * ctx
            self.cache[key] = V
        return self.cache[key]

    def S(self, score, smooth, fill=None):
        key = ("S", score, tuple(smooth or ()), tuple(fill or ()))
        if key not in self.cache:
            self.cache[key] = raw_scores(self.V(smooth, fill), score, self.fit)
        return self.cache[key]

    def prod(self, smooth=None):
        key = ("prod", tuple(smooth or ()))
        if key not in self.cache:
            st = R.AX.segment_state(self.V(smooth))
            self.cache[key] = st
        return self.cache[key]

    def bass(self, mode):
        key = ("bass", mode)
        if key not in self.cache:
            self.cache[key] = R.bass_root_score(self.s["B"], mode) if self.s.get("B") is not None else None
        return self.cache[key]

    def key(self, shift: int = 0):
        if shift:
            Pk = R.key_posterior(self.s["V"])
            tonic = np.roll(Pk[:12] + Pk[12:], shift)
            return R.key_prior_scores(np.concatenate([tonic, np.zeros(12)]), self.fit["key_table"])
        if "key" not in self.cache:
            if self.fit.get("key_table") is None:
                self.cache["key"] = None
            else:
                Pk = R.key_posterior(self.s["V"])
                tonic = Pk[:12] + Pk[12:]
                self.cache["key"] = R.key_prior_scores(np.concatenate([tonic, np.zeros(12)]), self.fit["key_table"])
        return self.cache["key"]

    def nn(self, k=8):
        if "nn" not in self.cache:
            V = self.s["V"]
            n = V.shape[0]
            Xn = R.normalize(V, "l2")
            pad = np.pad(Xn, ((2, 2), (0, 0)), mode="edge")
            F = np.concatenate([pad[i:i + n] for i in range(5)], axis=1)
            F = F / np.clip(np.linalg.norm(F, axis=1, keepdims=True), 1e-9, None)
            Sim = F @ F.T
            for d in range(-2, 3):
                idx = np.arange(max(0, -d), min(n, n - d))
                Sim[idx, idx + d] = -np.inf
            self.cache["nn"] = np.argsort(-Sim, axis=1)[:, :k]
        return self.cache["nn"]


def weights(pre: Pre, cfg: Dict) -> np.ndarray:
    sc = cfg["score"]
    sm = cfg.get("smooth")
    if sc == "prod":
        return pre.prod(sm).weights
    if sc == "gated":
        st = pre.prod(sm)
        W = st.weights.copy()
        lo = st.status == "LOW_EVIDENCE"
        if lo.any():
            W[lo] = R.softmax(st.r[lo], cfg["tau"])
        if cfg.get("chord_tau"):                                   # replace excess-fit shares by a softmax too
            ch = st.status == "CHORD"
            if ch.any():
                W[ch] = R.softmax(st.r[ch], cfg["chord_tau"])
        return W
    G = pre.S(sc, sm, cfg.get("fill")) / cfg["tau"]
    if cfg.get("bass_beta"):
        b = pre.bass(cfg.get("bass_mode", "root"))
        if b is not None:
            G = G + cfg["bass_beta"] * b
    if cfg.get("key_lambda"):
        kp = pre.key(cfg.get("key_shift", 0))
        if kp is not None:
            G = G + cfg["key_lambda"] * kp[None, :]
    if cfg.get("qual_lambda"):
        G = G + cfg["qual_lambda"] * pre.fit["qual_logp"][None, :]
    if cfg.get("rep_alpha"):
        G = G + cfg["rep_alpha"] * G[pre.nn()].mean(1)
    if cfg.get("hmm_pstay"):
        L = np.exp(G - G.max(1, keepdims=True))
        A = R.transition_matrix(cfg["hmm_pstay"], pre.fit["A_switch"] if cfg.get("hmm_learned") else None)
        return R.forward_backward(L, A)
    return R.softmax(G, 1.0)


def evaluate(pres: List[Pre], cfg: Dict, mask_key: Optional[str] = None) -> List[Dict]:
    out = []
    for p in pres:
        W = weights(p, cfg)
        m = E.song_metrics(W, p.s["refs"], p.s["dur"], mask=p.s.get(mask_key) if mask_key else None)
        m["id"] = p.s["id"]
        out.append(m)
    return out


def agg1(per):
    a = E.aggregate(per, n_boot=1)
    return {k: v["mean"] for k, v in a.items()}


def grid_search(pres: List[Pre], base: Dict, grid: Dict[str, list], criterion: str) -> Dict:
    """Exhaustive search over `grid` (cartesian) around `base`; minimize the dev criterion ('nll' or 'compat_mae')."""
    keys = list(grid)
    best, table = None, []
    for vals in itertools.product(*[grid[k] for k in keys]):
        cfg = dict(base, **dict(zip(keys, vals)))
        a = agg1(evaluate(pres, cfg))
        row = {"cfg": cfg, **{m: a.get(m) for m in ("nll", "compat_mae", "compat_mse", "severe_err_share", "exact", "root", "w_ref",
                                                     "max_w", "penalized_chord_tones", "rewarded_clashes")}}
        table.append(row)
        if best is None or row[criterion] < best[criterion]:
            best = row
    return {"best": best, "table": table}
