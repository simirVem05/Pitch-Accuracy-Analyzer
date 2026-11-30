#!/usr/bin/env python3
"""
Billboard dev (still dev only, before held-out): placebo controls and grid extensions for the context factors.
  quality placebo    song-independent chord-quality frequency prior (key- and transition-free)
  wrong-key placebo  key prior with the tonic posterior rotated by a tritone
  hmm + quality      uniform-switch HMM plus the quality placebo (does the learned transition table add more than
                     chord-type frequency?)
  grid extensions    where the stage-1b optimum sat on a grid edge
Re-freezes results/bb_frozen_beats.json with the dev-best configurations of this check (recorded as a deviation).
"""
from __future__ import annotations

import json

import common as C
import harness as Hn
from billboard_experiments import load_split


def main():
    dev = load_split("dev")
    fit = Hn.fit_components(dev)
    pres = [Hn.Pre(s, fit) for s in dev]
    sel = json.load(open(C.RESULTS / "bb_select_beats.json"))
    frozen = json.load(open(C.RESULTS / "bb_frozen_beats.json"))
    out = {}
    for crit, tag in (("nll", "opNLL"), ("compat_mae", "opMAE")):
        ac = frozen[f"acoustic_{tag}"]
        acv = Hn.grid_search(pres, ac, {"tau": [ac["tau"]]}, crit)["best"][crit]
        r = {"acoustic": acv}
        def g(base, grid):
            b = Hn.grid_search(pres, base, grid, crit)["best"]
            return {"cfg": b["cfg"], crit: b[crit], "gain": b[crit] - acv, "exact": b["exact"], "compat_mae": b["compat_mae"], "nll": b["nll"]}
        r["quality_placebo"] = g(ac, {"qual_lambda": [0.25, 0.5, 1, 2, 3, 4, 6]})
        r["key_extended"] = g(ac, {"key_lambda": [0.5, 1, 2, 3, 4, 6]})
        kl = r["key_extended"]["cfg"]["key_lambda"]
        r["wrong_key_placebo"] = g(ac, {"key_lambda": [kl], "key_shift": [6]})
        r["key_plus_quality"] = g(ac, {"key_lambda": [kl], "qual_lambda": [0.5, 1, 2]})
        r["hmm_uniform_ext"] = g(ac, {"hmm_pstay": [0.3, 0.5, 0.85, 0.93, 0.97, 0.985, 0.993]})
        r["hmm_learned_ext"] = g(ac, {"hmm_pstay": [0.3, 0.5, 0.85, 0.93, 0.97, 0.985, 0.993], "hmm_learned": [True]})
        p = r["hmm_uniform_ext"]["cfg"]["hmm_pstay"]
        r["hmm_uniform_plus_quality"] = g(ac, {"hmm_pstay": [p], "qual_lambda": [0.5, 1, 2, 3, 4]})
        r["repetition_ext"] = g(ac, {"rep_alpha": [0.5, 1, 1.5, 2, 3]})
        r["bass_ext"] = g(ac, {"bass_beta": [1, 2, 3, 4, 6], "bass_mode": ["root", "tone"]})
        out[crit] = r
        for k, v in r.items():
            if k != "acoustic":
                print(crit, f"{k:26s}", v["cfg"], round(v[crit], 4), "gain", round(v["gain"], 4), flush=True)
        # re-freeze single-factor configs with the extended grids, and two combined configurations:
        # 'combined' (greedy over genuine-context factors) and 'combined_placebo' (same structure, placebo priors)
        frozen[f"key_{tag}"] = r["key_extended"]["cfg"]
        frozen[f"hmm_uniform_{tag}"] = r["hmm_uniform_ext"]["cfg"]
        frozen[f"hmm_learned_{tag}"] = r["hmm_learned_ext"]["cfg"]
        frozen[f"repetition_{tag}"] = r["repetition_ext"]["cfg"]
        frozen[f"bass_{tag}"] = r["bass_ext"]["cfg"]
        frozen[f"quality_placebo_{tag}"] = r["quality_placebo"]["cfg"]
        order = sorted([("hmm_learned", r["hmm_learned_ext"]), ("key", r["key_extended"]), ("repetition", r["repetition_ext"]),
                        ("bass", r["bass_ext"])], key=lambda kv: kv[1]["gain"])
        grids = {"hmm_learned": {"hmm_pstay": [0.5, 0.85, 0.93, 0.97, 0.985, 0.993], "hmm_learned": [True]},
                 "key": {"key_lambda": [0.5, 1, 2, 3, 4, 6]}, "repetition": {"rep_alpha": [0.5, 1, 1.5, 2, 3]},
                 "bass": {"bass_beta": [0.5, 1, 2, 3, 4], "bass_mode": ["root", "tone"]}}
        cfg, cur = dict(ac), acv
        path = []
        for name, v in order:
            if v["gain"] >= 0:
                continue
            b = Hn.grid_search(pres, dict(cfg), grids[name], crit)["best"]
            if b[crit] < cur - 1e-4:
                cfg, cur = b["cfg"], b[crit]; path.append((name, cur))
        frozen[f"combined_{tag}"] = cfg
        pl = {k: v for k, v in cfg.items() if k not in ("key_lambda", "hmm_learned", "key_shift")}
        pb = Hn.grid_search(pres, pl, {"qual_lambda": [0.5, 1, 2, 3, 4]}, crit)["best"]
        frozen[f"combined_placebo_{tag}"] = pb["cfg"]
        out[crit]["combined_path"] = path
        out[crit]["combined"] = {"cfg": cfg, crit: cur}
        out[crit]["combined_placebo"] = {"cfg": pb["cfg"], crit: pb[crit], "compat_mae": pb["compat_mae"], "nll": pb["nll"]}
        print(crit, "combined", cfg, round(cur, 4), "| placebo-structured", pb["cfg"], round(pb[crit], 4), flush=True)
    json.dump(out, open(C.RESULTS / "bb_context_checks.json", "w"), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else float(o))
    json.dump(frozen, open(C.RESULTS / "bb_frozen_beats.json", "w"), indent=1, default=list)


if __name__ == "__main__":
    main()
