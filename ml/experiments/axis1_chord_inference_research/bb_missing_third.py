#!/usr/bin/env python3
"""
Billboard dev: incomplete-chord analysis. Segments whose reference chord has a third (maj/min families) are split by
whether that third is weak in the segment's treble chroma (< 0.3 x max). For each method: exact set, family (maj vs
min vs power...), weight on the correct third-family, compatibility MAE on the subset. Adds the 'context fill'
single factor (dev grid) for the frozen set. Dev only.
"""
from __future__ import annotations

import json

import numpy as np

import common as C
import evalm as E
import harness as Hn
from billboard_experiments import load_split


def masks(s):
    r = s["refs"]
    V = s["V"]; vn = V / np.clip(V.max(1, keepdims=True), 1e-12, None)
    third = np.full(len(V), -1)
    for i in range(len(V)):
        if r["supported"][i] and r["family"][i] in ("maj", "min"):
            third[i] = (r["root"][i] + (4 if r["family"][i] == "maj" else 3)) % 12
    has = third >= 0
    weak = has & (vn[np.arange(len(V)), np.clip(third, 0, 11)] < 0.3)
    return {"weak_third": weak, "clear_third": has & ~weak}


def main():
    dev = load_split("dev")
    fit = Hn.fit_components(dev)
    for s in dev:
        s.update(masks(s))
    pres = [Hn.Pre(s, fit) for s in dev]
    tot = sum(s["dur"][s["weak_third"] | s["clear_third"]].sum() for s in dev)
    share_weak = sum(s["dur"][s["weak_third"]].sum() for s in dev) / tot
    frozen = json.load(open(C.RESULTS / "bb_frozen_beats.json"))
    out = {"share_of_triad_family_time_with_weak_third": share_weak, "methods": {}}
    fill_grid = Hn.grid_search(pres, dict(frozen["acoustic_opMAE"]), {"fill": [(4, 0.25), (4, 0.5), (8, 0.25), (8, 0.5), (8, 1.0), (16, 0.5), (16, 1.0)]},
                               "compat_mae")["best"]
    fill_nll = Hn.grid_search(pres, dict(frozen["acoustic_opNLL"]), {"fill": [(4, 0.25), (4, 0.5), (8, 0.25), (8, 0.5), (8, 1.0), (16, 0.5), (16, 1.0)]},
                              "nll")["best"]
    frozen["context_fill_opMAE"] = fill_grid["cfg"]
    frozen["context_fill_opNLL"] = fill_nll["cfg"]
    out["context_fill_dev"] = {"opMAE": {k: fill_grid[k] for k in ("cfg", "compat_mae", "exact", "nll")},
                               "opNLL": {k: fill_nll[k] for k in ("cfg", "compat_mae", "exact", "nll")}}
    print("fill", fill_grid["cfg"], round(fill_grid["compat_mae"], 4), "| nll", fill_nll["cfg"], round(fill_nll["nll"], 4))
    for name in ("baseline", "acoustic_opMAE", "quality_placebo_opMAE", "key_opMAE", "hmm_uniform_opMAE", "repetition_opMAE",
                 "context_fill_opMAE", "combined_opMAE", "combined_placebo_opMAE", "acoustic_opNLL", "combined_opNLL", "context_fill_opNLL"):
        cfg = dict(frozen[name])
        if cfg.get("smooth"):
            cfg["smooth"] = tuple(cfg["smooth"])
        if cfg.get("fill"):
            cfg["fill"] = tuple(cfg["fill"])
        row = {}
        for mk in ("weak_third", "clear_third"):
            per = Hn.evaluate(pres, cfg, mask_key=mk)
            a = Hn.agg1(per)
            # weight on the reference third-family (same root, same maj/min family), and share predicted as power/sus
            wf, pw, dd = 0.0, 0.0, 0.0
            for p in pres:
                W = np.nan_to_num(Hn.weights(p, cfg)); s = p.s; m = s[mk]
                for i in np.flatnonzero(m):
                    r, f = s["refs"]["root"][i], s["refs"]["family"][i]
                    fam_ok = np.array([(r in C.ROOTS_OF_SET[k]) and (f in Hn.R.SET_FAMILIES[k]) for k in range(C.K)])
                    wf += s["dur"][i] * W[i, fam_ok].sum()
                    top = int(W[i].argmax())
                    pw += s["dur"][i] * bool(Hn.R.SET_FAMILIES[top] & {"power", "sus"})
                    dd += s["dur"][i]
            row[mk] = {"exact": a["exact"], "family": a["family"], "root": a["root"], "compat_mae": a["compat_mae"], "nll": a["nll"],
                       "weight_on_reference_family": wf / dd, "top1_power_or_sus": pw / dd}
        out["methods"][name] = {"cfg": cfg, **row}
        w = row["weak_third"]
        print(f"{name:26s} weak3: exact {w['exact']:.3f} fam {w['family']:.3f} wFam {w['weight_on_reference_family']:.3f} power/sus {w['top1_power_or_sus']:.3f} mae {w['compat_mae']:.4f} | clear3 mae {row['clear_third']['compat_mae']:.4f}", flush=True)
    C.dump("bb_missing_third.json", out)
    json.dump(frozen, open(C.RESULTS / "bb_frozen_beats.json", "w"), indent=1, default=list)


if __name__ == "__main__":
    main()
