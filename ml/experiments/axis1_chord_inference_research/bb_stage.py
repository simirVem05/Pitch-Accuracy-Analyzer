#!/usr/bin/env python3
"""
Billboard dev selection (stages 1, 1b, 2) and the single held-out evaluation.

  python bb_stage.py select [beats|grid05]   -> results/bb_select_<grid>.json, results/bb_frozen_<grid>.json
  python bb_stage.py heldout [beats|grid05]  -> results/bb_heldout_<grid>.json (reads the frozen file; run once)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import common as C
import evalm as E
import harness as Hn
from billboard_experiments import load_split

TAUS = {"pearson": [0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25], "cosine": [0.003, 0.006, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15],
        "harm": [0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25], "learned": [0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25]}
CONTEXT = {
    "bass": {"bass_beta": [0.25, 0.5, 1.0, 2.0, 3.0], "bass_mode": ["root", "tone"]},
    "key": {"key_lambda": [0.25, 0.5, 1.0, 2.0]},
    "repetition": {"rep_alpha": [0.25, 0.5, 1.0]},
    "hmm_uniform": {"hmm_pstay": [0.5, 0.7, 0.85, 0.93, 0.97]},
    "hmm_learned": {"hmm_pstay": [0.5, 0.7, 0.85, 0.93, 0.97], "hmm_learned": [True]},
    "smooth": {"smooth": [(1, 0.5), (1, 0.5, 0.25), (1, 1), (1, 1, 1)]},
}


def select(grid: str):
    t0 = time.time()
    dev = load_split("dev", grid=grid)
    fit = Hn.fit_components(dev)
    pres = [Hn.Pre(s, fit) for s in dev]
    out = {"grid": grid, "n_songs": len(dev), "profile_counts": fit["profile_counts"], "baseline": Hn.agg1(Hn.evaluate(pres, {"score": "prod"})),
           "stage1": {}, "stage1b": {}, "stage2": {}}
    print("baseline", {k: round(out["baseline"][k], 4) for k in ("compat_mae", "compat_mse", "nll", "exact")}, flush=True)
    best = {}
    for crit in ("nll", "compat_mae"):
        cands = {}
        for sc, taus in TAUS.items():
            g = Hn.grid_search(pres, {"score": sc}, {"tau": taus}, crit)
            cands[sc] = g
        g = Hn.grid_search(pres, {"score": "gated"}, {"tau": [0.01, 0.02, 0.04, 0.08, 0.15, 0.3]}, crit)
        cands["gated_low_tau"] = g
        g = Hn.grid_search(pres, {"score": "gated"}, {"tau": [0.02, 0.08, 0.15], "chord_tau": [0.02, 0.05, 0.1, 0.2]}, crit)
        cands["gated_all_softmax"] = g
        out["stage1"][crit] = {k: {"best": v["best"], "table": v["table"]} for k, v in cands.items()}
        acoustic = min((v["best"] for k, v in cands.items() if not k.startswith("gated")), key=lambda r: r[crit])
        best[crit] = acoustic["cfg"]
        print(crit, "acoustic best", acoustic["cfg"], round(acoustic[crit], 4), flush=True)
        # stage 1b: each context factor alone on the best acoustic configuration
        out["stage1b"][crit] = {}
        for name, gr in CONTEXT.items():
            g = Hn.grid_search(pres, dict(best[crit]), gr, crit)
            out["stage1b"][crit][name] = {"best": g["best"], "table": g["table"],
                                          "gain_vs_acoustic": g["best"][crit] - acoustic[crit]}
            print(crit, name, g["best"]["cfg"], round(g["best"][crit], 4), "gain", round(g["best"][crit] - acoustic[crit], 4), flush=True)
        # stage 2: greedily add helpful factors in order of single-factor gain
        helpful = sorted([(v["gain_vs_acoustic"], k) for k, v in out["stage1b"][crit].items() if v["gain_vs_acoustic"] < 0])
        cfg = dict(best[crit]); cur = acoustic[crit]; path = []
        used_hmm = False
        for gain, name in helpful:
            if name.startswith("hmm") and used_hmm:
                continue
            g = Hn.grid_search(pres, dict(cfg), CONTEXT[name], crit)
            if g["best"][crit] < cur - 1e-4:
                cfg = g["best"]["cfg"]; cur = g["best"][crit]; path.append({"added": name, "cfg": cfg, crit: cur})
                used_hmm |= name.startswith("hmm")
            print(crit, "stage2 +", name, round(g["best"][crit], 4), flush=True)
        out["stage2"][crit] = {"path": path, "final_cfg": cfg, "final": cur}
    frozen = {"baseline": {"score": "prod"}}
    for crit in ("nll", "compat_mae"):
        tag = "opNLL" if crit == "nll" else "opMAE"
        frozen[f"acoustic_{tag}"] = best[crit]
        for name in CONTEXT:
            frozen[f"{name}_{tag}"] = out["stage1b"][crit][name]["best"]["cfg"]
        frozen[f"combined_{tag}"] = out["stage2"][crit]["final_cfg"]
        for gname in ("gated_low_tau", "gated_all_softmax"):
            frozen[f"{gname}_{tag}"] = out["stage1"][crit][gname]["best"]["cfg"]
    out["runtime_min"] = (time.time() - t0) / 60
    json.dump(out, open(C.RESULTS / f"bb_select_{grid}.json", "w"), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else float(o))
    json.dump(frozen, open(C.RESULTS / f"bb_frozen_{grid}.json", "w"), indent=1, default=list)
    print("frozen", len(frozen), "configs; minutes", round(out["runtime_min"], 1))


def heldout(grid: str):
    frozen = json.load(open(C.RESULTS / f"bb_frozen_{grid}.json"))
    outp = C.RESULTS / f"bb_heldout_{grid}.json"
    if outp.exists():
        raise SystemExit(f"{outp} exists: the held-out split is evaluated once")
    dev = load_split("dev", grid=grid)
    fit = Hn.fit_components(dev)                         # components fit on dev only
    ho = load_split("heldout", grid=grid)
    pres = [Hn.Pre(s, fit) for s in ho]
    res = {"grid": grid, "n_songs": len(ho), "configs": {}}
    per = {}
    for name, cfg in frozen.items():
        if cfg.get("smooth"):
            cfg["smooth"] = tuple(cfg["smooth"])
        if cfg.get("fill"):
            cfg["fill"] = tuple(cfg["fill"])
        t = time.time()
        per[name] = Hn.evaluate(pres, cfg)
        res["configs"][name] = {"cfg": cfg, "agg": E.aggregate(per[name]), "seconds": time.time() - t}
    for name in frozen:
        if name != "baseline":
            res["configs"][name]["paired_vs_baseline"] = {k: E.paired(per["baseline"], per[name], k) for k in
                                                          ("compat_mae", "compat_mse", "severe_err_share", "exact", "root", "nll")}
    json.dump(res, open(outp, "w"), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else float(o))
    for name, r in res["configs"].items():
        a = r["agg"]
        print(f"{name:28s} mae {a['compat_mae']['mean']:.4f} mse {a['compat_mse']['mean']:.4f} exact {a['exact']['mean']:.3f} root {a['root']['mean']:.3f} nll {a['nll']['mean']:.2f}",
              r.get("paired_vs_baseline", {}).get("compat_mae", {}).get("ci", ""))


if __name__ == "__main__":
    {"select": select, "heldout": heldout}[sys.argv[1]](sys.argv[2] if len(sys.argv) > 2 else "beats")
