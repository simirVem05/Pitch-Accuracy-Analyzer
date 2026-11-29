"""
Post-hoc checks for axis1_pop909_compatibility — written AFTER seeing results.json; not pre-registered,
not used to select anything.

1. PASSING / NEIGHBOR firings that the strict textbook calls UNEXPLAINED: are they explained once a stable
   extension (T2 under B) may act as the supporting neighbour (as found in experiment 6)?
2. Experiment 6's six corrections: dev and holdout profiles side by side.
3. Index validity: SR distribution by B tier, dev and holdout (does SR separate the tiers at all?).
4. Tempo robustness of the seconds rule vs a 1/2-beat rule (numbers from results.json, tabulated).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as AN  # noqa: E402

RU, CR, M = AN.RU, AN.CR, AN.M


def main() -> int:
    B = AN.build()
    T = B["T"]
    out = {"note": "post hoc; not pre-registered; not used for selection"}
    n = len(T["pc"])
    idx = np.arange(n)
    for g in ("dev", "holdout"):
        mask = (T["group"] == g) & (T["dom_q"] != "") & (T["covered"] >= 0.5) & ~np.isnan(T["HB"][:, 0])
        code = RU.context({k: T[k] for k in ("midi", "prev", "next", "dur")}, T["HB"], T["Haf100"], beat_s=0.6)
        cand = (np.nan_to_num(T["HB"], nan=1.0) < 0.5) & mask[:, None]
        # relaxed textbook: neighbours supported at T1/T2 under B instead of chord tones
        hp, ip = T["prev"] >= 0, np.where(T["prev"] >= 0, T["prev"], 0)
        hn, inx = T["next"] >= 0, np.where(T["next"] >= 0, T["next"], 0)
        sH = T["HB"][idx, T["pc"]]
        ps = hp & (np.nan_to_num(sH[ip]) >= 2 / 3 - 1e-9)
        ns = hn & (np.nan_to_num(sH[inx]) >= 2 / 3 - 1e-9)
        m = RU.cand_midi(T["midi"])
        dp, dn = m - T["midi"][ip][:, None], T["midi"][inx][:, None] - m
        st = lambda d: (np.abs(d) >= 1) & (np.abs(d) <= 2)  # noqa: E731
        relPT = ps[:, None] & ns[:, None] & st(dp) & st(dn) & (np.sign(dp) == np.sign(dn))
        relNT = ps[:, None] & ns[:, None] & st(dp) & st(dn) & (T["midi"][inx] == T["midi"][ip])[:, None]
        res = {}
        for c, nm, rel in ((1, "PASSING", relPT), (2, "NEIGHBOR", relNT)):
            f = (code == c) & cand & (T["tb"] == 8)
            res[nm] = {"textbook_unexplained_fires": int(f.sum()), "valid_with_extension_support": int((f & rel).sum())}
        out.setdefault("passing_neighbor_extension_support", {})[g] = res
    R = json.loads((HERE / "results.json").read_text())
    six = ["maj|6", "sus2|6", "sus4|6", "power|6", "dim|5", "dim|8"]
    out["exp6_corrections"] = {c: {g: ({k: R["cells"][g][c].get(k) for k in ("A", "B", "n", "pieces", "explained_share", "SR", "share_dur_ge_1", "tb_classes")}
                                       if c in R["cells"][g] else "no occurrences") for g in ("dev", "holdout")} for c in six}
    for g in ("dev", "holdout"):
        by = {}
        for c in R["cells"][g].values():
            if isinstance(c, dict) and not c["chord_tone"] and c["n"] >= 50 and c.get("SR") is not None:
                by.setdefault(c["B"], []).append(c["SR"])
        out.setdefault("SR_by_tier", {})[g] = {t: {"cells": len(v), "median": float(np.median(v)), "iqr": [float(np.percentile(v, 25)), float(np.percentile(v, 75))]} for t, v in sorted(by.items())}
    ce = R["context_eval"]["dev"]
    out["tempo_robustness_dev"] = {f"seconds rule @{t} BPM": {"recall": ce[f"D@{t}BPM"]["recall_sung_explained_NCT"], "forgiveness": ce[f"D@{t}BPM"]["forgiveness_unexplained_alternatives"]} for t in (70, 100, 130)}
    out["tempo_robustness_dev"]["1/2-beat rule (any tempo)"] = {"recall": ce["Dprime_theta0.5"]["recall_sung_explained_NCT"], "forgiveness": ce["Dprime_theta0.5"]["forgiveness_unexplained_alternatives"]}
    (HERE / "posthoc_checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
