#!/usr/bin/env python3
"""
Per-beat bass aggregation study (dev only): for each extractor x aggregation x threshold, on BS dev and P2 dev (clean and
Demucs), the per-segment bass pitch class (argmax of b) against the ground-truth segment bass (the rendered bass note
with the largest overlap), and how well the reliability q separates right from wrong (AUROC), plus accuracy when
q >= 0.5 and coverage. Also: accuracy by bass role (root / third / fifth / seventh / passing / pedal / anticipation) and
on segments that contain a reference chord change. -> results/bass_aggregation_dev.json
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

import bassagg as BA
import cb
import exp as X

E = X.E
EXTS = ("pyin", "crepe_tiny", "cqt_chroma", "combined_pyin_chroma", "combined_tinycrepe_chroma", "hsum", "yin", "crepe_full")
THR = (0.1, 0.3, 0.5)


def main():
    sets = {}
    for src in ("suite", "p2"):
        for cond in ("demucs", "clean"):
            sets[f"{src}_{cond}"] = X.load_audio(src, "dev", cond, EXTS)
    out = {}
    for name, recs in sets.items():
        res = {}
        for ex in EXTS:
            if not all(ex in r["tracks"] for r in recs):
                continue
            for how in BA.AGGS:
                for thr in THR if how in ("dur", "longest", "persist", "dominant") else (0.0,):
                    rows = defaultdict(list)
                    for r in recs:
                        b, q = BA.aggregate(r["tracks"][ex], r["edges"], how, thr)
                        g = r["gt_bass_pc"]; ok = g >= 0
                        est = b.argmax(1)
                        has = q > 0
                        rows["correct"] += list((est == g)[ok & has]); rows["q"] += list(q[ok & has])
                        rows["dur"] += list(r["dur"][ok & has])
                        rows["n_ref"].append(int(ok.sum())); rows["n_has"].append(int((ok & has).sum()))
                        rows["false_bass"] += list(q[~ok])               # q where the ground truth has no bass
                        for role in set(r["gt_bass_role"]):
                            m = ok & has & (np.array(r["gt_bass_role"]) == role)
                            rows["role_" + role] += list((est == g)[m])
                        m = ok & has & r["boundary"]
                        rows["boundary"] += list((est == g)[m])
                    c = np.array(rows["correct"], float); q = np.array(rows["q"]); d = np.array(rows["dur"])
                    hi = q >= 0.5
                    res[f"{ex}|{how}|{thr}"] = {
                        "seg_acc": float(np.average(c, weights=d)) if c.size else None,
                        "coverage": float(sum(rows["n_has"]) / max(sum(rows["n_ref"]), 1)),
                        "q_auroc": E.auroc(q, c.astype(bool)) if 0 < c.mean() < 1 else None,
                        "acc_q_ge_0.5": float(c[hi].mean()) if hi.any() else None, "share_q_ge_0.5": float(hi.mean()) if c.size else None,
                        "mean_q_where_no_bass": float(np.mean(rows["false_bass"])) if rows["false_bass"] else None,
                        "boundary_acc": float(np.mean(rows["boundary"])) if rows["boundary"] else None,
                        "by_role": {k[5:]: float(np.mean(v)) for k, v in rows.items() if k.startswith("role_") and v}}
        out[name] = res
        top = sorted(res.items(), key=lambda kv: -(kv[1]["seg_acc"] or 0))[:8]
        print("==", name)
        for k, v in top:
            print(f"  {k:40s} acc={v['seg_acc']:.3f} cov={v['coverage']:.2f} auc={v['q_auroc'] or float('nan'):.2f} "
                  f"acc|q>=.5={v['acc_q_ge_0.5'] or float('nan'):.3f} ({v['share_q_ge_0.5'] or 0:.2f}) noBass_q={v['mean_q_where_no_bass'] or 0:.2f}")
    cb.dump("bass_aggregation_dev.json", out)


if __name__ == "__main__":
    main()
