"""
Generic research inference pipeline over beat segments (research only; no vocal input).

  V (n,12) segment treble/accompaniment chroma, B (n,12) optional bass chroma, song-level context from V only.
  cfg: score in {prod, gated, pearson, cosine, harm, learned, gauss}, tau, smooth, bass_beta, bass_mode,
       key_lambda, rep_alpha, hmm_pstay, hmm_learned, uncertain (explicit diffuse fallback)
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

import recog as R

HARM_T = R.harmonic_templates()


def scores(V: np.ndarray, cfg: Dict, fit: Dict) -> np.ndarray:
    s = cfg["score"]
    if s in ("pearson", "gated"):
        return R.pearson(V)
    if s == "cosine":
        return R.cosine(V)
    if s == "harm":
        return R.pearson_templates(V, HARM_T)
    if s == "learned":
        return R.pearson_templates(V, fit["learned_T"])
    if s == "gauss":
        return R.gaussian_scores(V, fit["profile"])
    raise ValueError(s)


def infer(song: Dict, cfg: Dict, fit: Dict) -> Dict[str, np.ndarray]:
    V = song["V"]
    if cfg.get("smooth"):
        V = R.neighbour_smooth(V, cfg["smooth"])
    if cfg["score"] == "prod":
        W, status = R.production_weights(V)
        return {"W": W, "status": status}
    if cfg["score"] == "gated":
        W, status, ev = R.gated_weights(V, tau_low=cfg.get("tau", R.AX.TAU), gamma=cfg.get("gamma", R.AX.GAMMA),
                                        kappa=cfg.get("kappa", R.AX.KAPPA))
        return {"W": W, "status": status, "ev": ev}
    S = scores(V, cfg, fit)
    G = S / cfg["tau"]                                  # acoustic logits; context terms are added in logit units
    if cfg.get("bass_beta") and song.get("B") is not None:
        G = G + cfg["bass_beta"] * R.bass_root_score(song["B"], cfg.get("bass_mode", "root"))
    if cfg.get("key_lambda"):
        Pk = R.key_posterior(song["V"])
        tonic = Pk[:12] + Pk[12:]                       # mode-agnostic tonic posterior (Billboard annotates tonic only)
        G = G + cfg["key_lambda"] * R.key_prior_scores(np.concatenate([tonic, np.zeros(12)]), fit["key_table"])[None, :]
    if cfg.get("rep_alpha"):
        G = R.repetition_smooth(G, V, alpha=cfg["rep_alpha"])
    if cfg.get("hmm_pstay"):
        L = np.exp(G - G.max(1, keepdims=True))
        A = R.transition_matrix(cfg["hmm_pstay"], fit.get("A_switch") if cfg.get("hmm_learned") else None)
        W = R.forward_backward(L, A)
    else:
        W = R.softmax(G, 1.0)
    return {"W": W, "status": np.full(len(W), "SCORED", object)}
