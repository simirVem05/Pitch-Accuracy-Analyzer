#!/usr/bin/env python3
"""
GuitarSet dev: context factors on production CENS at beat level (cross-dataset transfer of the symbolic components:
transitions, tonic table and quality prior come from Billboard dev chord labels; GuitarSet's 10 dev progressions are
too few to learn them). Adds the frozen configurations to results/guitarset_select.json.
"""
from __future__ import annotations

import json

import common as C
import harness as Hn
from billboard_experiments import load_split
from guitarset_experiments import load


def main():
    bb = Hn.fit_components(load_split("dev"))
    dev = load("dev", "cens", "beat")
    own = Hn.fit_components(dev)
    fit = dict(own, A_switch=bb["A_switch"], key_table=bb["key_table"], qual_logp=bb["qual_logp"])
    pres = [Hn.Pre(s, fit) for s in dev]
    sel = json.load(open(C.RESULTS / "guitarset_select.json"))
    grids = {"hmm_uniform": {"hmm_pstay": [0.5, 0.85, 0.93, 0.97, 0.985, 0.993]},
             "hmm_learned": {"hmm_pstay": [0.5, 0.85, 0.93, 0.97, 0.985, 0.993], "hmm_learned": [True]},
             "key": {"key_lambda": [0.5, 1, 2, 3, 4]}, "quality_placebo": {"qual_lambda": [0.5, 1, 2, 3, 4]},
             "repetition": {"rep_alpha": [0.5, 1, 2, 3]}, "context_fill": {"fill": [(4, 0.25), (4, 0.5), (8, 0.5), (8, 1.0), (16, 0.5)]}}
    out = {}
    for crit, tag, base in (("compat_mae", "opMAE", {"score": "cosine", "tau": 0.02}), ("nll", "opNLL", {"score": "pearson", "tau": 0.1})):
        acv = Hn.grid_search(pres, base, {"tau": [base["tau"]]}, crit)["best"][crit]
        res = {"acoustic": acv}
        for name, g in grids.items():
            b = Hn.grid_search(pres, dict(base), g, crit)["best"]
            res[name] = {"cfg": b["cfg"], crit: b[crit], "gain": b[crit] - acv}
            sel["frozen"][f"cens_beat_{name}_{tag}"] = {"repwin": "cens|beat", "cfg": b["cfg"]}
            print(crit, name, b["cfg"], round(b[crit], 4), "gain", round(b[crit] - acv, 4), flush=True)
        cfg, cur = dict(base), acv
        for gain, name in sorted((v["gain"], k) for k, v in res.items() if k != "acoustic" and v["gain"] < 0 and k != "quality_placebo"):
            if name == "hmm_uniform" and cfg.get("hmm_pstay"):
                continue
            if name == "hmm_learned" and cfg.get("hmm_pstay"):
                continue
            b = Hn.grid_search(pres, dict(cfg), grids[name], crit)["best"]
            if b[crit] < cur - 1e-4:
                cfg, cur = b["cfg"], b[crit]
        res["combined"] = {"cfg": cfg, crit: cur}
        sel["frozen"][f"cens_beat_combined_{tag}"] = {"repwin": "cens|beat", "cfg": cfg}
        sel["frozen"][f"cens_beat_acoustic_{tag}"] = {"repwin": "cens|beat", "cfg": base}
        print(crit, "combined", cfg, round(cur, 4), flush=True)
        out[crit] = res
    sel["context"] = out
    sel["context_components"] = "transitions, tonic table and quality prior from Billboard dev labels (cross-dataset)"
    json.dump(sel, open(C.RESULTS / "guitarset_select.json", "w"), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else float(o))


if __name__ == "__main__":
    main()
