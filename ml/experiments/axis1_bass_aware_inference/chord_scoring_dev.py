#!/usr/bin/env python3
"""Dev-only comparison of bass-scoring choices at fixed temporal settings (no new selection; descriptive):
with no HMM (A's sharp tau) and with the learned HMM at D's intermediate (tau 0.05, p 0.5) settings, the best compat MAE
over beta for every bass table x extractor x q_mode x evidence form (log vs linear). BS dev + P2 dev Demucs, and Billboard
dev (NNLS). -> results/chord_scoring_dev.json"""
from __future__ import annotations

import itertools
import json

import cb
import exp as X
from audio_select import EXTS

BETAS = [0.5, 1.0, 2.0, 3.0]
TABLES = ["root", "root9", "tones", "inversion", "empirical"]


def run(dev, fit, bases, bass_opts):
    out = {}
    for bname, base in bases.items():
        for bo, table, form in itertools.product(bass_opts, TABLES, ("log", "linear")):
            best = None
            for beta in BETAS:
                cfg = dict(base, beta=beta, bass_table=table, bass=dict(bo), bass_form=form)
                per = {n: X.agg(X.evaluate(rs, cfg, fit)) for n, rs in dev.items()}
                m = sum(p["compat_mae"] for p in per.values()) / len(per)
                if best is None or m < best[0]:
                    best = (m, beta, {n: round(p["compat_mae"], 5) for n, p in per.items()}, {n: round(p["root_interp"], 4) for n, p in per.items()})
            key = f"{bname}|{json.dumps(bo, sort_keys=True)}|{table}|{form}"
            out[key] = {"mean_mae": best[0], "beta": best[1], "per_set_mae": best[2], "per_set_root": best[3]}
            print(key, round(best[0], 4), best[1], flush=True)
        per = {n: X.agg(X.evaluate(rs, base, fit)) for n, rs in dev.items()}
        out[f"{bname}|no_bass"] = {"mean_mae": sum(p["compat_mae"] for p in per.values()) / len(per),
                                   "per_set_mae": {n: round(p["compat_mae"], 5) for n, p in per.items()},
                                   "per_set_root": {n: round(p["root_interp"], 4) for n, p in per.items()}}
    return out


def main():
    fr = json.load(open(cb.RESULTS / "frozen_audio.json"))
    bb_dev = X.load_billboard("dev"); A = X.fit_transitions(bb_dev)
    tables = X.p_tables()
    for k, tab in fr["empirical_tables"].items():
        tables[f"empirical|{k}"] = X.BI.p_table("empirical", tab)
    fit = {"A_interp": A, "p_tables": tables}
    dev = {"bs_dev": X.load_audio("suite", "dev", "demucs", EXTS), "p2_dev": X.load_audio("p2", "dev", "demucs", EXTS)}
    bases = {"no_hmm": {"tau": 0.02}, "learned_hmm": {"tau": 0.05, "p_stay": 0.5, "learned": True}}
    opts = [{"extractor": e, "agg": a, "thr": t, "q_mode": qm} for (e, a, t) in
            (("pyin", "longest", 0.1), ("combined_pyin_chroma", "dominant", 0.1), ("crepe_tiny", "dur", 0.3), ("cqt_chroma", "conf", 0.0))
            for qm in ("agg", "one")]
    res = {"audio": run(dev, fit, bases, opts)}
    sel = json.load(open(cb.RESULTS / "bb_select.json"))
    fitb = {"A_interp": A, "p_tables": X.p_tables(sel["empirical_table"])}
    import random
    sub = sorted(bb_dev, key=lambda r: cb.C.stable_hash01("csd:" + str(r["id"])))[:150]
    res["billboard_dev150"] = run({"bb_dev150": sub}, fitb, bases, [{"q_mode": "energy"}, {"q_mode": "conc"}, {"q_mode": "one"}])
    cb.dump("chord_scoring_dev.json", res)


if __name__ == "__main__":
    main()
