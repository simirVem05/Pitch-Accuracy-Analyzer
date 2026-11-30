#!/usr/bin/env python3
"""
McGill Billboard: baseline and candidate chord inference on Chordino NNLS chroma (dev for selection, held-out once).

  python billboard_experiments.py dev        # single-factor ablations + parameter grids on dev
  python billboard_experiments.py heldout    # frozen configurations (results/billboard_frozen.json) on held-out

Beat grid: derived from salami bar lines (coincides with annotated chord changes in 94% of cases -> optimistic,
an oracle-like beat tracker). Condition 'grid05' re-segments on a fixed 0.5 s grid (runtime-realistic).
"""
from __future__ import annotations

import json
import sys
import time
from typing import Dict, List

import numpy as np

import common as C
import evalm as E
import pipeline as P
import recog as R

BB = C.ARCHIVE / "billboard"


def load_split(split: str, grid: str = "beats", limit: int = 0) -> List[Dict]:
    man = json.load(open(BB / "manifest.json"))["songs"]
    ids = sorted(int(k) for k, m in man.items() if m["split"] == split)
    if limit:
        ids = ids[:limit]
    songs = []
    for sid in ids:
        z = np.load(BB / f"{sid:04d}.npz")
        if grid == "beats":
            edges, V, B, ref, pur = z["edges"], z["seg_treble"], z["seg_bass"], list(z["ref"]), z["purity"]
        else:
            import prep_billboard as PB
            t = z["frame_t"].astype(float)
            edges = np.arange(t[0], t[-1], 0.5)
            V, _ = PB.seg_means(t, z["treble"].astype(float), edges)
            B, _ = PB.seg_means(t, z["bass"].astype(float), edges)
            lab = list(zip(z["lab_start"], z["lab_end"], z["lab_label"]))
            ref, pur = PB.segment_refs(edges, lab)
        dur = np.diff(edges)
        ok = V.sum(1) > 0
        refs = E.prepare_refs(ref)
        refs["chord"] &= ok
        tonic = None
        for line in open(C.BILLBOARD / f"{sid:04d}" / "salami_chords.txt"):
            if line.startswith("# tonic:"):
                try:
                    tonic = C.note_pc(line.split(":", 1)[1].strip())
                except ValueError:
                    tonic = None
                break
        songs.append({"id": sid, "V": V, "B": B, "dur": dur, "refs": refs, "purity": np.asarray(pur), "group": man[str(sid)]["group"],
                      "tonic": tonic})
    return songs


def fit_components(dev: List[Dict]) -> Dict:
    Vs, roots, quals, ws, seqs, keyrows = [], [], [], [], [], []
    for s in dev:
        r = s["refs"]
        m = r["supported"] & (s["purity"] >= 0.8) & (s["V"].sum(1) > 0)
        Vs.append(s["V"][m]); roots.append(r["root"][m]); quals.append(r["qual"][m]); ws.append(s["dur"][m])
        seqs.append(np.where(r["supported"], r["kset"], -1))
    V, roots, quals, ws = np.concatenate(Vs), np.concatenate(roots), np.concatenate(quals), np.concatenate(ws)
    prof = R.fit_quality_profiles(V, roots, quals, ws, how="max")
    fit = {"profile": prof, "learned_T": R.learned_template_matrix(prof), "A_switch": R.relative_transition_counts(seqs)}
    # chord-given-tonic table from the annotated tonic (salami header); mode-agnostic (mode is not annotated)
    rows = []
    for s in dev:
        if s.get("tonic") is None:
            continue
        r = s["refs"]
        for k, sup in zip(r["kset"], r["supported"]):
            if sup and k >= 0:
                rows.append((int(k), s["tonic"], 0))
    fit["key_table"] = R.chord_given_key_table(rows)
    fit["profile_counts"] = prof["n"].tolist()
    return fit


def run(songs: List[Dict], cfg: Dict, fit: Dict):
    per = []
    t0 = time.perf_counter()
    for s in songs:
        out = P.infer(s, cfg, fit)
        m = E.song_metrics(out["W"], s["refs"], s["dur"])
        m["id"] = s["id"]
        per.append(m)
    return per, time.perf_counter() - t0


def fit_tau(songs: List[Dict], cfg: Dict, fit: Dict, grid) -> Dict:
    best = None
    curve = []
    for tau in grid:
        c = dict(cfg, tau=tau)
        per, _ = run(songs, c, fit)
        agg = E.aggregate(per, n_boot=1)
        curve.append({"tau": tau, "nll": agg["nll"]["mean"], "compat_mae": agg["compat_mae"]["mean"], "exact": agg["exact"]["mean"]})
        if best is None or agg["nll"]["mean"] < best[1]:
            best = (tau, agg["nll"]["mean"])
    return {"tau": best[0], "curve": curve}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    dev = load_split("dev", limit=limit)
    print("dev songs", len(dev), flush=True)
    fit = fit_components(dev)
    res = {"n_songs": len(dev), "configs": {}}
    base_cfg = {"score": "prod"}
    base, rt = run(dev, base_cfg, fit)
    res["configs"]["baseline_prod"] = {"cfg": base_cfg, "agg": E.aggregate(base), "runtime_s": rt}
    print("baseline", {k: round(v["mean"], 4) for k, v in res["configs"]["baseline_prod"]["agg"].items()}, flush=True)
    json.dump(res, open(C.RESULTS / f"billboard_{mode}_probe.json", "w"), indent=1, default=float)
