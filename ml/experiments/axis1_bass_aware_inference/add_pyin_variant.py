#!/usr/bin/env python3
"""Pre-evaluation addition (protocol deviation 9): F_pyin = F with the bass source restricted to pyin|longest|0.1, the
configuration whose reliability is near zero on bass-free segments (bass_temporal_aggregation.md). Same staged dev
search as F (D's tau/p -> bass grid -> tau x p x bass_kappa). Appended to results/frozen_audio.json before any eval
set is opened."""
from __future__ import annotations

import json

import cb
import exp as X
import select_cfg as SC
from audio_select import EXTS


def main():
    fr = json.load(open(cb.RESULTS / "frozen_audio.json"))
    bb_dev = X.load_billboard("dev"); A = X.fit_transitions(bb_dev); del bb_dev
    dev = {"bs_dev": X.load_audio("suite", "dev", "demucs", EXTS), "p2_dev": X.load_audio("p2", "dev", "demucs", EXTS)}
    tables = X.p_tables()
    for k, tab in fr["empirical_tables"].items():
        tables[f"empirical|{k}"] = X.BI.p_table("empirical", tab)
    fit = {"A_interp": A, "p_tables": tables}
    bc = {"extractor": "pyin", "agg": "longest", "thr": 0.1, "q_mode": "agg"}
    log = {}
    for c in SC.CRITS:
        base = dict(fr["frozen"][c]["D"], bass={})
        gb = X.grid(dev, base, {"beta": SC.BETAS, "bass_table": SC.TABLES, "bass": [bc], "bass.q_mode": ["agg", "sqrt", "one"]}, fit, criteria=(c,))
        gt = X.grid(dev, gb["best"][c]["cfg"], {"tau": SC.TAUS, "p_stay": SC.PSTAY, "bass_kappa": [0.0, 0.5, 1.0]}, fit, criteria=(c,))
        fr["frozen"][c]["F_pyin"] = gt["best"][c]["cfg"]
        per = {n: X.agg(X.evaluate(rs, gt["best"][c]["cfg"], fit)) for n, rs in dev.items()}
        log[c] = {"cfg": gt["best"][c]["cfg"], "dev": per}
        print(c, json.dumps(gt["best"][c]["cfg"]), {n: round(v["compat_mae"], 4) for n, v in per.items()}, {n: round(v["root_interp"], 3) for n, v in per.items()}, flush=True)
    cb.dump("frozen_audio.json", fr)
    cb.dump("add_pyin_variant.json", SC.to_json(log))


if __name__ == "__main__":
    main()
