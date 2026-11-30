#!/usr/bin/env python3
"""
One-time evaluation of FROZEN configurations (results/frozen_audio.json, results/bb_select.json) on an evaluation set.

  python eval_frozen.py bs_eval        BS variant 2, Demucs (primary) and clean
  python eval_frozen.py p2_eval        P2 eval pieces, Demucs (primary) and clean
  python eval_frozen.py bb_co          Billboard CASD-overlap entries (follow-up; NNLS domain, Billboard-frozen configs)
  python eval_frozen.py bs_dev|p2_dev  the same report on dev (for the record; not an evaluation)
  python eval_frozen.py bb_heldout     previously examined Billboard held-out (follow-up, labelled as such)

Writes results/eval_<set>.json: per family x operating point the bootstrap aggregate overall and per subset, and the
paired differences that the recommendation criteria use (F-D, D-baseline, F-baseline, B-A, E-C, D-C, F-E, F_sets-F).
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import cb
import exp as X

EXTS = ("pyin", "crepe_tiny", "cqt_chroma", "combined_pyin_chroma", "combined_tinycrepe_chroma", "hsum")
PAIRS = (("D", "F"), ("baseline", "D"), ("baseline", "F"), ("A", "B"), ("C", "E"), ("C", "D"), ("E", "F"), ("F", "F_sets"),
         ("baseline", "A"), ("A", "D"), ("D", "F_pyin"), ("F", "F_pyin"), ("baseline", "F_pyin"))
SUBSETS = ("all", "one_beat_chord", "le_two_beat_chord", "boundary", "interior", "inverted", "root_position", "bass_not_root",
           "bass_passing", "bass_pedal", "bass_anticipation", "bass_third", "bass_fifth", "bass_seventh", "bass_none")


def fit_for(domain):
    bb_dev = X.load_billboard("dev")
    A = X.fit_transitions(bb_dev)
    if domain == "audio":
        fr = json.load(open(cb.RESULTS / "frozen_audio.json"))
        tables = X.p_tables()
        for k, tab in fr["empirical_tables"].items():
            tables[f"empirical|{k}"] = X.BI.p_table("empirical", tab)
        return fr["frozen"], {"A_interp": A, "p_tables": tables}
    sel = json.load(open(cb.RESULTS / "bb_select.json"))
    return sel["frozen"], {"A_interp": A, "p_tables": X.p_tables(sel["empirical_table"])}


def evaluate_set(recs, frozen, fit, groups):
    out = {}
    for crit, fams in frozen.items():
        res = {}
        per_all = {}
        for fam, cfg in fams.items():
            outs = X.run_many(recs, cfg, fit)
            sub = {}
            for sname in SUBSETS:
                per, gr = [], []
                for r, o, g in zip(recs, outs, groups):
                    m = X.masks(r).get(sname)
                    if m is None:
                        continue
                    per.append(X.metrics(o, r, None if sname == "all" else m)); gr.append(g)
                if per and any(p.get("_sup_dur", 0) > 0 for p in per):
                    sub[sname] = X.boot_agg(per, groups=gr)
                    sub[sname]["_n_segments"] = int(sum(p.get("_n_sup", 0) for p in per))
                if sname == "all":
                    per_all[fam] = per
            res[fam] = {"cfg": cfg, "subsets": sub}
        pairs = {}
        for a, b in PAIRS:
            if a in per_all and b in per_all:
                pairs[f"{b}-{a}"] = {k: X.boot_paired(per_all[a], per_all[b], k, groups=groups) for k in
                                     ("compat_mae", "compat_mse", "nll_interp", "root_interp", "exact", "severe_err_share")}
        out[crit] = {"families": res, "paired": pairs}
    return out


def main():
    name = sys.argv[1]
    t0 = time.time()
    if name in ("bs_eval", "p2_eval", "bs_dev", "p2_dev"):
        src = "suite" if name.startswith("bs") else "p2"
        split = name.split("_")[1]
        frozen, fit = fit_for("audio")
        res = {}
        for cond in ("demucs", "clean"):
            recs = X.load_audio(src, split, cond, EXTS)
            res[cond] = evaluate_set(recs, frozen, fit, [r["id"] for r in recs])
            res[cond]["n_recordings"] = len(recs)
    else:
        frozen, fit = fit_for("bb")
        split = {"bb_co": "casd", "bb_heldout": "heldout", "bb_dev": "dev"}[name]
        recs = X.load_billboard(split)
        res = {"nnls": evaluate_set(recs, frozen, fit, [r["group"] for r in recs])}
        res["nnls"]["n_recordings"] = len(recs)
        res["nnls"]["n_groups"] = len({r["group"] for r in recs})
    res["status"] = {"bs_eval": "fresh evaluation, opened once", "p2_eval": "fresh evaluation, opened once",
                     "bb_co": "follow-up (features examined once in the previous CASD weight evaluation)",
                     "bb_heldout": "previously examined held-out (follow-up)"}.get(name, "dev (not an evaluation)")
    res["seconds"] = time.time() - t0
    full = cb.ARCHIVE / "results_full"; full.mkdir(parents=True, exist_ok=True)    # bulky: Git-ignored archive
    (full / f"eval_{name}.json").write_text(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    # a compact tracked summary is written by summarize_eval.py
    # brief print
    for cond, rr in res.items():
        if not isinstance(rr, dict) or "compat_mae" not in rr:
            continue
        for crit in ("compat_mae", "compat_mse", "nll_interp"):
            fams = rr[crit]["families"]
            print(cond, crit, {f: round(v["subsets"]["all"]["compat_mae"]["mean"], 4) for f, v in fams.items()})
            print("   F-D", {k: (round(v["diff"], 4), [round(x, 4) for x in v["ci"]]) for k, v in rr[crit]["paired"].get("F-D", {}).items() if v})


if __name__ == "__main__":
    main()
