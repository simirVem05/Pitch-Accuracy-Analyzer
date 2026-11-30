#!/usr/bin/env python3
"""
CASD (D): recognizer weights vs the empirical distribution of four experts, on Billboard Chordino chroma of the
same recordings. 40 songs whose CASD timing was aligned to Billboard (casd_alignment.json, sharp-peak rule).
CASD songs are excluded from Billboard dev, so nothing here was used for selection.

Per CASD beat (shifted by the song's lag onto the Billboard timeline): treble/bass segment means of the NNLS chroma.
Expert distribution p over the 112 sets: each expert's chord counts 1/n_experts if its quality is one of the 11
frozen qualities. Beats where any expert's chord is unsupported or N are excluded from distribution metrics
(reported). Metrics (beat-duration weighted, song-cluster bootstrap):
  w_supported   predicted weight on sets chosen by at least one expert
  top1_in_experts, top1_majority, JSD(w, p), Brier sum_k (w_k - p_k)^2, cross-entropy -sum p log w (w clipped 1e-6)
  entropy agreement: Spearman between predicted entropy and expert entropy across beats
  compat: MAE of H(w) vs H(p) (mixture), mean MAE vs each expert; expert floor = leave-one-out expert vs others
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np
from scipy.stats import spearmanr

import casd_ambiguity as CA
import common as C
import evalm as E
import harness as Hn
import prep_billboard as PB
from billboard_experiments import load_split


def casd_songs():
    al = json.load(open(C.RESULTS / "casd_alignment.json"))["per_song"]
    out = []
    for s in CA.load():
        a = al[str(s["id"])]
        if not a["accepted_sharp_peak"]:
            continue
        z = np.load(C.ARCHIVE / f"billboard/{s['id']:04d}.npz")
        t = z["frame_t"].astype(float)
        edges = np.concatenate([s["times"], [s["times"][-1] + s["dur"][-1]]]) + a["lag_s"]
        V, cnt = PB.seg_means(t, z["treble"].astype(float), edges)
        B, _ = PB.seg_means(t, z["bass"].astype(float), edges)
        P = [[C.parse(l) for l in L] for L in s["labels"]]
        n = len(s["dur"])
        p = np.zeros((n, C.K)); ok = np.zeros(n, bool); vecs = np.full((n, len(P), 12), np.nan)
        for t_ in range(n):
            cs = [P[e][t_] for e in range(len(P))]
            ks = [C.vocab_index(c) if C.frozen_quality(c) else None for c in cs]
            if all(k is not None for k in ks):
                ok[t_] = True
                for e, (c, k) in enumerate(zip(cs, ks)):
                    p[t_, k] += 1 / len(cs)
                    vecs[t_, e] = C.reference_vector(c)
        maj = [Counter(P[e][t_].label for e in range(len(P))).most_common(1)[0][0] for t_ in range(n)]
        refs = E.prepare_refs(maj)
        refs["chord"] &= cnt > 0
        out.append({"id": s["id"], "V": V, "B": B, "dur": s["dur"], "p": p, "ok": ok & (cnt > 0), "vecs": vecs, "refs": refs,
                    "purity": np.ones(n)})
    return out


def metrics(W, s):
    m = s["ok"] & ~np.isnan(W[:, 0])
    if not m.any():
        return None
    w, p, d = np.clip(np.nan_to_num(W[m]), 0, 1), s["p"][m], s["dur"][m]
    mix = 0.5 * (w + p)
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log(np.where(a > 0, a, 1) / np.clip(b, 1e-12, None)), 0), 1)  # noqa: E731
    jsd = 0.5 * kl(w, mix) + 0.5 * kl(p, mix)
    top = w.argmax(1)
    Hw = C.compat_from_weights(w); Hp = C.compat_from_weights(p)
    V = s["vecs"][m]
    ind = np.nanmean(np.abs(Hw[:, None, :] - V), axis=(1, 2))
    ne = V.shape[1]
    loo = np.mean([np.abs(V[:, e] - np.nanmean(np.delete(V, e, 1), 1)).mean(1) for e in range(ne)], 0)
    went = -np.sum(np.where(w > 0, w * np.log(np.where(w > 0, w, 1)), 0), 1)
    pent = -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0), 1)
    wm = lambda x: float(np.sum(x * d) / d.sum())  # noqa: E731
    return {"_w": float(d.sum()), "w_supported": wm((w * (p > 0)).sum(1)), "top1_in_experts": wm(p[np.arange(len(top)), top] > 0),
            "top1_majority": wm(top == p.argmax(1)), "jsd": wm(jsd), "brier": wm(((w - p) ** 2).sum(1)),
            "cross_entropy": wm(-(p * np.log(np.clip(w, 1e-6, None))).sum(1)), "max_w": wm(w.max(1)),
            "entropy_spearman": float(spearmanr(went, pent).correlation) if np.std(pent) > 0 and np.std(went) > 0 else np.nan,
            "compat_mae_vs_mixture": wm(np.abs(Hw - Hp).mean(1)), "compat_mae_vs_individual_expert": wm(ind),
            "expert_floor_loo_vs_others": wm(loo), "beats": int(m.sum())}


KEYS = ("w_supported", "top1_in_experts", "top1_majority", "jsd", "brier", "cross_entropy", "max_w", "entropy_spearman",
        "compat_mae_vs_mixture", "compat_mae_vs_individual_expert", "expert_floor_loo_vs_others")


def agg(rows, seed=20261129):
    rng = np.random.default_rng(seed)
    w = np.array([r["_w"] for r in rows])
    res = {}
    idx = rng.integers(0, len(rows), size=(2000, len(rows)))
    for k in KEYS:
        x = np.array([r[k] for r in rows], float)
        ok = ~np.isnan(x)
        mean = float(np.sum(x[ok] * w[ok]) / w[ok].sum()) if k != "entropy_spearman" else float(np.nanmean(x))
        xb, wb = np.where(ok, x, 0)[idx], np.where(ok, w, 0)[idx]
        bs = (xb * wb).sum(1) / wb.sum(1)
        res[k] = {"mean": mean, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return res


def main():
    grid = sys.argv[1] if len(sys.argv) > 1 else "beats"
    frozen = json.load(open(C.RESULTS / f"bb_frozen_{grid}.json"))
    dev = load_split("dev", grid=grid)
    fit = Hn.fit_components(dev)
    songs = casd_songs()
    pres = [Hn.Pre(s, fit) for s in songs]
    excluded = float(sum(s["dur"][~s["ok"]].sum() for s in songs) / sum(s["dur"].sum() for s in songs))
    out = {"songs": len(songs), "share_of_beat_time_excluded_unsupported_or_N": excluded, "configs": {}}
    for name, cfg in frozen.items():
        if cfg.get("smooth"):
            cfg["smooth"] = tuple(cfg["smooth"])
        rows = [r for r in (metrics(Hn.weights(p, cfg), p.s) for p in pres) if r]
        out["configs"][name] = {"cfg": cfg, "agg": agg(rows)}
        a = out["configs"][name]["agg"]
        print(f"{name:26s} JSD {a['jsd']['mean']:.3f} CE {a['cross_entropy']['mean']:.2f} w_sup {a['w_supported']['mean']:.3f} "
              f"compat_mix {a['compat_mae_vs_mixture']['mean']:.3f} compat_ind {a['compat_mae_vs_individual_expert']['mean']:.3f} "
              f"floor {a['expert_floor_loo_vs_others']['mean']:.3f} maxw {a['max_w']['mean']:.2f} ent_rho {a['entropy_spearman']['mean']:.2f}")
    C.dump(f"casd_weights_{grid}.json", out)


if __name__ == "__main__":
    main()
