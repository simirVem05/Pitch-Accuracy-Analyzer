#!/usr/bin/env python3
"""
Billboard dev: baseline + single-factor candidates (protocol stage 1). tau is fit by dev NLL; context strengths
by dev compatibility-vector MAE. Writes results/billboard_dev_ablation.json and per-song metrics to the archive.
"""
from __future__ import annotations

import json
import pickle
import sys
import time

import numpy as np

import common as C
import evalm as E
from billboard_experiments import fit_components, load_split, run, fit_tau

TAU_GRID = {"pearson": [0.01, 0.02, 0.04, 0.06, 0.1, 0.15, 0.25, 0.4], "cosine": [0.005, 0.01, 0.02, 0.04, 0.06, 0.1, 0.2],
            "harm": [0.01, 0.02, 0.04, 0.06, 0.1, 0.15, 0.25], "learned": [0.01, 0.02, 0.04, 0.06, 0.1, 0.15, 0.25],
            "gauss": [1, 2, 4, 8, 16, 32, 64], "gated": [0.01, 0.02, 0.04, 0.08, 0.15, 0.3]}


def summarize(per):
    a = E.aggregate(per)
    return {k: a[k] for k in a}


def main():
    grid = sys.argv[1] if len(sys.argv) > 1 else "beats"
    dev = load_split("dev", grid=grid)
    fit = fit_components(dev)
    out = {"grid": grid, "n_songs": len(dev), "fit": {"profile_counts": fit["profile_counts"]}, "stage1": {}, "tau_curves": {}}
    persong = {}
    base, rt = run(dev, {"score": "prod"}, fit)
    persong["baseline_prod"] = base
    out["stage1"]["baseline_prod"] = {"cfg": {"score": "prod"}, "agg": summarize(base), "runtime_s": rt}
    print("baseline", round(out["stage1"]["baseline_prod"]["agg"]["compat_mae"]["mean"], 4), flush=True)
    for score, taus in TAU_GRID.items():
        ft = fit_tau(dev, {"score": score}, fit, taus)
        out["tau_curves"][score] = ft["curve"]
        cfg = {"score": score, "tau": ft["tau"]}
        per, rt = run(dev, cfg, fit)
        persong[score] = per
        out["stage1"][score] = {"cfg": cfg, "agg": summarize(per), "runtime_s": rt, "paired_vs_baseline": E.paired(base, per)}
        print(score, cfg, {k: round(out["stage1"][score]["agg"][k]["mean"], 4) for k in ("compat_mae", "exact", "root", "nll", "w_ref")}, flush=True)
    json.dump(out, open(C.RESULTS / f"billboard_dev_ablation_{grid}.json", "w"), indent=1, default=float)
    C.ARCHIVE.mkdir(parents=True, exist_ok=True)
    pickle.dump(persong, open(C.ARCHIVE / f"billboard_dev_persong_{grid}.pkl", "wb"))


if __name__ == "__main__":
    main()
