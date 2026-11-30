#!/usr/bin/env python3
"""
POST-HOC (after every held-out evaluation; no selection): evidence reliability and calibration on Billboard held-out,
GuitarSet held-out (cens|beat, performed) and POP909 audio holdout.
  - production: time share, exact/root accuracy and max weight by evidence status; LOW_EVIDENCE segments with
    max weight >= 0.9 (the Paradise 92% F5 pattern) and their accuracy
  - AUROC for top-1 correctness of: best excess fit, Pearson margin, production max weight, informativeness Ic,
    candidate max weight
  - accuracy at 25/50/75/100% coverage (most confident first)
  - ECE of max weight for baseline and candidates
"""
from __future__ import annotations

import json

import numpy as np

import common as C
import evalm as E
import harness as Hn


def collect(pres, cfgs):
    rows = {k: {"dur": [], "correct": [], "maxw": [], "root_ok": []} for k in cfgs}
    ev = {"c_best": [], "margin": [], "Ic": [], "status": [], "dur": [], "correct": [], "maxw": [], "root_ok": []}
    for p in pres:
        r = p.s["refs"]; d = p.s["dur"]
        sup = r["supported"]
        st = p.prod()
        for name, cfg in cfgs.items():
            W = np.nan_to_num(Hn.weights(p, cfg))
            top = W.argmax(1)
            m = sup & (W.sum(1) > 0)
            rows[name]["dur"] += list(d[m]); rows[name]["correct"] += list((top == r["kset"])[m])
            rows[name]["maxw"] += list(W.max(1)[m])
            rows[name]["root_ok"] += [r["root"][i] in C.ROOTS_OF_SET[top[i]] for i in np.flatnonzero(m)]
        W = np.nan_to_num(st.weights); top = W.argmax(1); m = sup & (W.sum(1) > 0)
        ev["c_best"] += list(st.c.max(1)[m]); ev["margin"] += list(st.margin[m]); ev["Ic"] += list(st.Ic[m])
        ev["status"] += list(st.status[m]); ev["dur"] += list(d[m]); ev["correct"] += list((top == r["kset"])[m])
        ev["maxw"] += list(W.max(1)[m]); ev["root_ok"] += [r["root"][i] in C.ROOTS_OF_SET[top[i]] for i in np.flatnonzero(m)]
    to = lambda x: {k: np.array(v) for k, v in x.items()}  # noqa: E731
    return {k: to(v) for k, v in rows.items()}, to(ev)


def acc_cov(score, correct, dur):
    o = np.argsort(-score)
    cd = np.cumsum(dur[o]); tot = cd[-1]
    out = {}
    for q in (0.25, 0.5, 0.75, 1.0):
        k = int(np.searchsorted(cd, q * tot)) + 1
        out[f"{int(q * 100)}%"] = float(np.average(correct[o][:k], weights=dur[o][:k]))
    return out


def analyse(pres, cfgs):
    rows, ev = collect(pres, cfgs)
    d, cor = ev["dur"], ev["correct"].astype(float)
    res = {"production_by_status": {}}
    for s in ("CHORD", "LOW_EVIDENCE"):
        m = ev["status"] == s
        hi = m & (ev["maxw"] >= 0.9)
        res["production_by_status"][s] = {"time_share": float(d[m].sum() / d.sum()), "exact": float(np.average(cor[m], weights=d[m])),
                                          "root": float(np.average(ev["root_ok"][m], weights=d[m])), "mean_max_weight": float(np.average(ev["maxw"][m], weights=d[m])),
                                          "share_with_max_weight_ge_0.9": float(d[hi].sum() / d[m].sum()),
                                          "exact_when_max_weight_ge_0.9": float(np.average(cor[hi], weights=d[hi])) if hi.any() else None}
    res["auroc_for_production_top1_correct"] = {k: E.auroc(ev[k], ev["correct"], d) for k in ("c_best", "margin", "Ic", "maxw")}
    res["accuracy_vs_coverage_production"] = {k: acc_cov(ev[k], cor, d) for k in ("c_best", "margin", "maxw")}
    res["candidates"] = {}
    for name, r in rows.items():
        cal = E.calibration({"max_w": r["maxw"], "correct": r["correct"], "dur": r["dur"]})
        res["candidates"][name] = {"exact": float(np.average(r["correct"], weights=r["dur"])), "mean_max_weight": float(np.average(r["maxw"], weights=r["dur"])),
                                   "ece": cal["ece"], "reliability": cal["bins"], "auroc_maxw": E.auroc(r["maxw"], r["correct"], r["dur"]),
                                   "accuracy_vs_coverage": acc_cov(r["maxw"], r["correct"].astype(float), r["dur"])}
    return res


def main():
    from billboard_experiments import load_split
    import guitarset_experiments as G
    import pop909_experiments as P
    out = {}
    bbfit = Hn.fit_components(load_split("dev"))
    fr = json.load(open(C.RESULTS / "bb_frozen_beats.json"))
    cfgs = {k: fr[k] for k in ("baseline", "acoustic_opMAE", "acoustic_opNLL", "combined_opMAE", "combined_opNLL", "hmm_learned_opNLL")}
    out["billboard_heldout"] = analyse([Hn.Pre(s, bbfit) for s in load_split("heldout")], cfgs)
    gsel = json.load(open(C.RESULTS / "guitarset_select.json"))["frozen"]
    gfit = dict(Hn.fit_components(G.load("dev", "cens", "beat")), A_switch=bbfit["A_switch"], key_table=bbfit["key_table"], qual_logp=bbfit["qual_logp"])
    gc = {k: gsel[k]["cfg"] for k in ("baseline", "cens_beat_acoustic_opMAE", "cens_beat_acoustic_opNLL", "cens_beat_combined_opMAE", "cens_beat_combined_opNLL")}
    for v in gc.values():
        if v.get("fill"):
            v["fill"] = tuple(v["fill"])
    out["guitarset_heldout"] = analyse([Hn.Pre(s, gfit) for s in G.load("heldout", "cens", "beat")], gc)
    pf = json.load(open(C.RESULTS / "pop909_frozen_aud_cens.json"))
    pfit = Hn.fit_components(P.load("dev", "aud_cens"))
    pc = {k: pf[k] for k in ("baseline", "acoustic_opMAE", "acoustic_opNLL", "combined_opMAE", "combined_opNLL")}
    out["pop909_audio_holdout"] = analyse([Hn.Pre(s, pfit) for s in P.load("holdout", "aud_cens")], pc)
    C.dump("posthoc_evidence.json", out)
    for ds, r in out.items():
        print(ds, json.dumps(r["production_by_status"]), "AUROC", {k: round(v, 3) for k, v in r["auroc_for_production_top1_correct"].items()})
        for n, c in r["candidates"].items():
            print("   ", f"{n:28s} exact {c['exact']:.3f} maxw {c['mean_max_weight']:.2f} ECE {c['ece']:.3f} AUROC {c['auroc_maxw']:.3f} acc@25% {c['accuracy_vs_coverage']['25%']:.3f}")


if __name__ == "__main__":
    main()
