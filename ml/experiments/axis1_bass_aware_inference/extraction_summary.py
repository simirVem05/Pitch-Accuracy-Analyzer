#!/usr/bin/env python3
"""
Aggregate bass-extraction rows. The voicing-confidence threshold of every extractor is chosen on BS dev Demucs stems
(max frame voicing F1) and then applied unchanged everywhere. -> results/extraction_summary.json
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

import cb

THRS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
MET = ("pc_accuracy_on_ref_voiced", "pc_accuracy_when_both_voiced", "f0_within_50c", "octave_error_share",
       "median_abs_cents_when_pc_correct", "conf_auroc_pc_correct", "voicing_recall", "voicing_precision")


def load(source):
    p = cb.ARCHIVE / "results_full" / f"extraction_{source}_rows.json"
    return json.load(open(p)) if p.exists() else []


def mean(rows, k):
    x = np.array([r.get(k, np.nan) for r in rows], float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else None


def main():
    rows = {s: load(s) for s in ("suite", "synth27", "guitarset", "p2")}
    exts = sorted({r["extractor"] for r in rows["suite"]})
    thr = {}
    for e in exts:
        dev = [r for r in rows["suite"] if r["extractor"] == e and r["split"] == "dev" and r["cond"] == "demucs"]
        thr[e] = max(THRS, key=lambda t: mean(dev, f"voicing_f1@{t}") or -1)
    out = {"threshold_selected_on": "BS dev demucs, max voicing F1", "thresholds": thr, "tables": {}}
    for s, rs in rows.items():
        groups = defaultdict(list)
        for r in rs:
            groups[(r["extractor"], r["cond"], r["split"])].append(r)
        tab = {}
        for (e, cond, split), g in sorted(groups.items()):
            t = thr.get(e, 0.3)
            audio = sum(r["audio_s"] for r in g)
            d = {"n": len(g), "threshold": t, "seconds_per_audio_minute": float(sum(r["seconds"] for r in g) / audio * 60),
                 "voicing_f1": mean(g, f"voicing_f1@{t}"), "pc_acc_overall": mean(g, f"pc_acc_overall@{t}"),
                 "onset_f1": mean(g, f"onset_f1@{t}")}
            d.update({k: mean(g, k) for k in MET})
            tab[f"{e}|{cond}|{split}"] = d
        out["tables"][s] = tab
    # by condition / timbre for the suite (Demucs, both splits)
    by = defaultdict(dict)
    for e in exts:
        for key in ("condition", "timbre"):
            g = defaultdict(list)
            for r in rows["suite"]:
                if r["extractor"] == e and r["cond"] == "demucs":
                    g[r[key]].append(r)
            by[key][e] = {k: {"pc_acc_overall": mean(v, f"pc_acc_overall@{thr[e]}"), "pc_on_voiced": mean(v, "pc_accuracy_on_ref_voiced"),
                              "voicing_f1": mean(v, f"voicing_f1@{thr[e]}")} for k, v in sorted(g.items())}
    out["suite_demucs_by"] = by
    cb.dump("extraction_summary.json", out)
    for s, tab in out["tables"].items():
        print("==", s)
        for k, d in tab.items():
            print(f"  {k:42s} pcOv={d['pc_acc_overall'] or 0:.3f} pcV={d['pc_accuracy_on_ref_voiced'] or 0:.3f} vF1={d['voicing_f1'] or 0:.3f} "
                  f"on={d['onset_f1'] or 0:.3f} oct={d['octave_error_share'] if d['octave_error_share'] is not None else float('nan'):.3f} "
                  f"auc={d['conf_auroc_pc_correct'] or float('nan'):.2f} s/min={d['seconds_per_audio_minute']:.1f} thr={d['threshold']}")


if __name__ == "__main__":
    main()
