#!/usr/bin/env python3
"""
Demucs-domain dev selection (the production domain): BS dev + P2 dev, Demucs stems, production beats and CENS.

  transitions          learned on Billboard dev references (real harmony; rotation-invariant), as in the previous study
  bass candidates      the top bass configurations of bass_aggregation.py (dev), passed as whole configurations
  empirical bass table learned per bass configuration on P2 dev Demucs only (BS dev is deliberately inversion-heavy)
-> results/audio_select.json, results/frozen_audio.json (frozen before any eval set is opened)
"""
from __future__ import annotations

import json
import sys

import exp as X
import select_cfg as SC
import cb

EXTS = ("pyin", "crepe_tiny", "cqt_chroma", "combined_pyin_chroma", "combined_tinycrepe_chroma", "hsum")


def bass_candidates():
    """Rule fixed after the dev aggregation study and before any chord-inference result (bass_aggregation_dev.json):
    best pYIN aggregation with reliability AUROC >= 0.9; best pYIN+chroma combination; best cheap tracker (CREPE tiny);
    the zero-cost low-band chroma. Ranked by the mean of BS-dev and P2-dev Demucs per-beat bass accuracy."""
    agg = json.load(open(cb.RESULTS / "bass_aggregation_dev.json"))
    keys = set(agg["suite_demucs"]) & set(agg["p2_demucs"])
    sc = {k: (0.5 * (agg["suite_demucs"][k]["seg_acc"] + agg["p2_demucs"][k]["seg_acc"]),
              0.5 * ((agg["suite_demucs"][k]["q_auroc"] or 0) + (agg["p2_demucs"][k]["q_auroc"] or 0))) for k in keys}
    pick = [max((k for k in sc if k.startswith("pyin|") and sc[k][1] >= 0.9), key=lambda k: sc[k][0]),
            max((k for k in sc if k.startswith("combined_pyin_chroma|")), key=lambda k: sc[k][0]),
            max((k for k in sc if k.startswith("crepe_tiny|")), key=lambda k: sc[k][0]),
            max((k for k in sc if k.startswith("cqt_chroma|")), key=lambda k: sc[k][0])]
    out = []
    for kk in pick:
        ex, how, thr = kk.split("|")
        out.append({"extractor": ex, "agg": how, "thr": float(thr), "q_mode": "agg"})
    return out, {k: {"seg_acc": sc[k][0], "q_auroc": sc[k][1]} for k in pick}


def main():
    bb_dev = X.load_billboard("dev")
    A = X.fit_transitions(bb_dev)
    del bb_dev
    dev = {"bs_dev": X.load_audio("suite", "dev", "demucs", EXTS), "p2_dev": X.load_audio("p2", "dev", "demucs", EXTS)}
    cands, scores = bass_candidates()
    print("bass candidates", scores, flush=True)
    tables = X.p_tables()
    learned = {}
    for bc in cands:
        tab = X.learn_bass_table(dev["p2_dev"], bc)
        learned[f"{bc['extractor']}|{bc['agg']}|{bc['thr']}"] = tab
        tables[f"empirical|{bc['extractor']}|{bc['agg']}|{bc['thr']}"] = X.BI.p_table("empirical", tab)
    fit = {"A_interp": A, "p_tables": tables}
    space = {"bass": cands, "q_mode": ["agg", "sqrt", "one"]}
    res = SC.select_all(dev, fit, space, log=lambda *a: print(*a, flush=True))
    res["bass_candidates"] = scores; res["empirical_tables"] = learned
    cb.dump("audio_select.json", SC.to_json(res))
    cb.dump("frozen_audio.json", SC.to_json({"frozen": res["frozen"], "empirical_tables": learned,
                                              "transitions": "Billboard dev references, rotation-invariant, smoothing 1"}))


if __name__ == "__main__":
    main()
