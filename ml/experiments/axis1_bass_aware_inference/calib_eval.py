#!/usr/bin/env python3
"""Calibration of the frozen configurations on the evaluation sets (same frozen configs, same single evaluation; an
additional metric computed after eval_frozen.py): ECE of the top interpretation's weight against exact interpretation
correctness, and of the root marginal against root correctness, duration-weighted, 10 bins. -> results/calibration_eval.json"""
from __future__ import annotations

import numpy as np

import bassinf as BI
import cb
import eval_frozen as EF
import exp as X


def ece(conf, ok, w, bins=10):
    e, tot = 0.0, w.sum()
    for a, b in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf >= a) & ((conf < b) if b < 1 else (conf <= b))
        if m.any():
            e += w[m].sum() / tot * abs(np.average(conf[m], weights=w[m]) - np.average(ok[m], weights=w[m]))
    return float(e)


def main():
    frozen, fit = EF.fit_for("audio")
    out = {}
    for name, src in (("bs_eval", "suite"), ("p2_eval", "p2")):
        recs = X.load_audio(src, "eval", "demucs", EF.EXTS)
        for crit, fams in frozen.items():
            for fam in ("baseline", "A", "D", "F", "F_pyin"):
                outs = X.run_many(recs, fams[fam], fit)
                C, OK, RC, ROK, W = [], [], [], [], []
                for r, o in zip(recs, outs):
                    sup = r["refs"]["supported"] & ~np.isnan(o["Wi"][:, 0])
                    Wi = np.nan_to_num(o["Wi"][sup]); ri = r["refs"]["interp"][sup]; root = r["refs"]["root"][sup]
                    if fam == "baseline":                      # production: set-level top weight vs set correctness
                        Ws = np.nan_to_num(o["Ws"][sup]); C.append(Ws.max(1)); OK.append(Ws.argmax(1) == r["refs"]["kset"][sup])
                    else:
                        C.append(Wi.max(1)); OK.append(Wi.argmax(1) == ri)
                    rw = np.stack([Wi[:, BI.ROOT == k].sum(1) for k in range(12)], 1)
                    RC.append(rw.max(1)); ROK.append(rw.argmax(1) == root); W.append(r["dur"][sup])
                c, ok, rc, rok, w = (np.concatenate(x) for x in (C, OK, RC, ROK, W))
                out[f"{name}|{crit}|{fam}"] = {"ece_top": ece(c, ok.astype(float), w), "mean_top_weight": float(np.average(c, weights=w)),
                                                "accuracy_top": float(np.average(ok, weights=w)), "ece_root": ece(rc, rok.astype(float), w),
                                                "mean_root_weight": float(np.average(rc, weights=w)), "root_accuracy": float(np.average(rok, weights=w))}
                print(name, crit, fam, {k: round(v, 3) for k, v in out[f"{name}|{crit}|{fam}"].items()}, flush=True)
    cb.dump("calibration_eval.json", out)


if __name__ == "__main__":
    main()
