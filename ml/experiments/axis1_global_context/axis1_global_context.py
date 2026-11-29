"""
Axis 1 Experiment 4 — global and section harmonic context for local chord identification.

Stages (protocol.md):
  0. calibration on synthetic frames: M5 affine maps, M6 (lambda, pf_single)
  1. synthetic songs F1-F5 (layers T and S) + explicit cases G1-G7 -> primary beta per prior
  2. experiment 3's 17-check battery for every new method
  3. all 63 real songs (read-only): descriptive comparison, stability, recovery proxy, timing

Usage, from the repo root:
    venv/bin/python ml/experiments/axis1_global_context/axis1_global_context.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MAIN = REPO / "data" / "main_data"
ARCHIVE = REPO / "data" / "experiment_archives" / "axis1_global_context"
X2_DIR = HERE.parent / "axis1_chord_compatibility"
X3_DIR = HERE.parent / "axis1_hybrid_chroma_chords"
for p in (HERE, X2_DIR, X3_DIR, REPO / "backend"):
    sys.path.insert(0, str(p))

import global_context_model as G  # noqa: E402
import synthetic_songs as SS  # noqa: E402
import chord_model as M  # noqa: E402
import hybrid_model as HM  # noqa: E402
import synthetic_audio as SA  # noqa: E402
import axis1_chord_compatibility as X2  # noqa: E402
import axis1_hybrid as E3  # noqa: E402

SEED = 20261128
PRIORS_MAIN = ["key", "vocab", "vocab_rep", "section"]
PRIORS_ABL = ["section_W8", "section_W32", "section_key", "vocab_R0", "key_shift"]
PLACEBOS_REAL = ["vocab_other", "quality"]
PARENT = {"section_W8": "section", "section_W32": "section", "section_key": "section", "vocab_R0": "vocab", "key_shift": "key",
          "vocab_other": "vocab", "quality": "vocab"}
NOISE_SIGMA, SHIFT_S = 0.10, 0.05
MARGIN_EDGES = (0.0, 0.01, 0.02, 0.04, np.inf)
TOL = 1e-9


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_of(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def bootstrap(x: np.ndarray, n: int = 10000, seed: int = SEED) -> Tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, x.size, size=(n, x.size))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ================================================================ shared pipeline


def song_pipeline(cens, t, beats, cal, ctx=None, with_nnls=True, timing=None) -> Dict[str, Any]:
    ctx = ctx or {}
    tm = time.perf_counter
    t0 = tm()
    edges = M.beat_segments(t, beats)
    v = M.segment_mean_chroma(cens, t, edges)
    dur = np.diff(edges)
    n = v.shape[0]
    L = G.local_state(v)
    W0 = G.chord_weights(L)
    Wc = G.base_chord_weights_for_vocab(L, W0)
    t1 = tm()
    pens, ptime = {}, {}

    def put(name, fn):
        a = tm()
        pens[name] = fn()
        ptime[name] = tm() - a

    keypost_box = {}

    def _key():
        p, post = G.pen_key(v, dur)
        keypost_box["global"] = post
        return p

    def _seckey():
        p, post = G.pen_key(v, dur, W=G.W_SECTION)
        keypost_box["section"] = post
        return p

    put("key", _key)
    put("vocab", lambda: G.pen_vocab(Wc, L))
    put("vocab_rep", lambda: G.pen_repetition(v, Wc, L))
    put("section", lambda: G.pen_vocab(Wc, L, W=G.W_SECTION, N0=G.N0_SECTION))
    put("section_W8", lambda: G.pen_vocab(Wc, L, W=8, N0=G.N0_SECTION))
    put("section_W32", lambda: G.pen_vocab(Wc, L, W=32, N0=G.N0_SECTION))
    put("section_key", _seckey)
    put("vocab_R0", lambda: G.pen_vocab(Wc, L, R=-1))
    put("key_shift", lambda: G.roll_keys(keypost_box["global"], int(ctx.get("key_shift", 0) or 0)) @ G.OUT_FRAC)
    if ctx.get("vocab_other") is not None:
        Vt, nc = ctx["vocab_other"]
        put("vocab_other", lambda: G.pen_from_totals(Vt, nc, n))
    if ctx.get("qfreq") is not None:
        put("quality", lambda: G.pen_quality(ctx["qfreq"], n))
    t2 = tm()
    weights = {"local": W0}
    for p_, pen in pens.items():
        for b in G.BETAS:
            weights[f"{p_}_b{b}"] = G.chord_weights(L, pen, b)
    t3 = tm()
    codes = None
    if with_nnls:
        codes = G.nnls_codes(v, cal["nnls"]["lam"], cal["nnls"]["pf_single"])
        weights["nnls"] = G.nnls_weights(L, codes, W0)
    t4 = tm()
    segH = {m: G.H_of(w) for m, w in weights.items()}
    for kname, kern in G.KERNELS.items():
        segH[kname] = G.kernel_H(v, kern, cal["affine"][kname], L.Ic)
    t5 = tm()
    if timing is not None:
        timing.update({"beat_segments_and_local_evidence": t1 - t0, "all_priors": t2 - t1, **{f"prior_{k}": x for k, x in ptime.items()},
                       "prior_weights_all_variants": t3 - t2, "nnls": t4 - t3, "tiers_and_kernels": t5 - t4})
    return {"edges": edges, "v": v, "dur": dur, "L": L, "W0": W0, "Wc": Wc, "pens": pens, "keypost": keypost_box["global"],
            "seckeypost": keypost_box["section"], "weights": weights, "segH": segH, "codes": codes}


def chord_methods(P) -> List[str]:
    return [m for m in P["weights"]]


# ================================================================ stage 0: calibration


def calibrate() -> Dict[str, Any]:
    print("stage 0: calibration frames", flush=True)
    VOC = G.VOCAB
    XA, yA = X2.synth_frames(VOC, X2.SEED_A, degraded=False)
    XA1, yA1 = X2.synth_frames(VOC, X2.SEED_A + 1, degraded=True)
    XB, yB = X2.synth_frames(VOC, X2.SEED_B, degraded=False)
    XD, yD = X2.synth_frames(VOC, X2.SEED_B + 1, degraded=True)
    sets = {}
    for name, (X, y) in {"A_clean": (XA, yA), "A_degraded_seed102": (XA1, yA1), "B_clean": (XB, yB), "B_degraded": (XD, yD)}.items():
        ok = y < G.K
        sets[name] = (X[ok], y[ok])
    out: Dict[str, Any] = {"frames": {k: int(len(v[1])) for k, v in sets.items()}, "affine": {}, "kernel_check": {}}
    XAc, yAc = sets["A_clean"]
    for kname, kern in G.KERNELS.items():
        S = G.kernel_raw(XAc, kern)
        a, b = G.fit_affine(S, G.TIERS[yAc])
        out["affine"][kname] = [a, b]
        res = {}
        for sname in ("B_clean", "B_degraded"):
            X, y = sets[sname]
            Hk = np.clip(a * G.kernel_raw(X, kern) + b, 0, 1)
            res[sname] = {"tier_concordance": float(np.nanmean(G.tier_concordance(Hk, G.TIERS[y]))),
                          "tier_MAE": float(np.mean(np.abs(Hk - G.TIERS[y])))}
        out["kernel_check"][kname] = res
    # local Pearson-based tiers on the same frames, for reference
    for sname in ("B_clean", "B_degraded"):
        X, y = sets[sname]
        L = G.local_state(X)
        Hl = G.H_of(G.chord_weights(L))
        ok = ~np.isnan(Hl[:, 0])
        out["kernel_check"].setdefault("local", {})[sname] = {"tier_concordance": float(np.nanmean(G.tier_concordance(Hl[ok], G.TIERS[y[ok]]))),
                                                             "tier_MAE": float(np.mean(np.abs(Hl[ok] - G.TIERS[y[ok]]))),
                                                             "top1": float(np.mean(G.top_of(G.chord_weights(L)) == y)),
                                                             "pearson_argmax_top1": float(np.mean(np.argmax(L.r, 1) == y))}
    # NNLS grid on set A (clean + degraded seed 102), subsampled every 3rd frame for cost
    grid = []
    sub = {k: (v[0][::3], v[1][::3]) for k, v in sets.items()}
    for lam in (0.005, 0.01, 0.02, 0.05):
        for pf in (1.5, 3.0):
            row = {"lam": lam, "pf_single": pf}
            for sname, (X, y) in sub.items():
                codes = G.nnls_codes(X, lam, pf)
                ch = codes[:, :G.K]
                row[f"{sname}_top1"] = float(np.mean((ch.sum(1) > 0) & (np.argmax(ch, 1) == y)))
                row[f"{sname}_mean_nonzero_chords"] = float(np.mean((ch > 1e-9).sum(1)))
                row[f"{sname}_single_atom_mass"] = float(np.mean(codes[:, G.K:].sum(1) / np.clip(codes.sum(1), 1e-12, None)))
            row["select_score"] = 0.5 * (row["A_clean_top1"] + row["A_degraded_seed102_top1"])
            grid.append(row)
            print(f"  nnls lam={lam} pf={pf}: A {row['A_clean_top1']:.3f}/{row['A_degraded_seed102_top1']:.3f}  B {row['B_clean_top1']:.3f}/{row['B_degraded_top1']:.3f}", flush=True)
    best = sorted(grid, key=lambda r: (-r["select_score"], r["lam"]))[0]
    out["nnls_grid"] = grid
    out["nnls"] = {"lam": best["lam"], "pf_single": best["pf_single"], "rule": "max mean top-1 over A_clean and A_degraded_seed102; ties -> smaller lambda"}
    # FISTA convergence check
    X, _ = sub["B_degraded"]
    a400 = G.nnls_codes(X[:300], best["lam"], best["pf_single"], iters=400)
    a2000 = G.nnls_codes(X[:300], best["lam"], best["pf_single"], iters=2000)
    out["nnls_convergence_max_abs_code_diff_400_vs_2000"] = float(np.max(np.abs(a400 - a2000)))
    out["nnls_convergence_top1_agreement"] = float(np.mean(np.argmax(a400[:, :G.K], 1) == np.argmax(a2000[:, :G.K], 1)))
    for sname in ("B_clean", "B_degraded"):
        X, y = sets[sname]
        codes = G.nnls_codes(X, best["lam"], best["pf_single"])
        out.setdefault("nnls_eval_full", {})[sname] = float(np.mean(np.argmax(codes[:, :G.K], 1) == y))
    return out


# ================================================================ stage 1: synthetic songs


FAMILIES = {"F1": 41, "F2": 42, "F2o": 43, "F3": 44, "F4": 45, "F5": 46}


def synth_methods(P) -> List[str]:
    return [m for m in P["segH"]]


def synthetic_stage(cal) -> Dict[str, Any]:
    rows: Dict[str, List] = {k: [] for k in ("layer", "family", "song", "cls", "truth", "diatonic", "borrowed", "status", "margin")}
    tops: Dict[str, List] = {}
    conc: Dict[str, List] = {}
    mae: Dict[str, List] = {}
    htier: Dict[str, List] = {}
    noise_diag: Dict[str, List] = {}
    songs_all = {f: SS.family_songs(f, 24, s) for f, s in FAMILIES.items()}
    cases = SS.explicit_cases()
    case_out: Dict[str, Any] = {}
    t_start = time.perf_counter()
    for layer in ("T", "S"):
        for fam, songs in list(songs_all.items()) + [("G", cases)]:
            for si, song in enumerate(songs):
                cens, t, beats = SS.render(song, layer, seed_of(f"{layer}:{song.name}"))
                P = song_pipeline(cens, t, beats, cal, ctx={"key_shift": 1 + seed_of("ks:" + song.name) % 11})
                tr = SS.segment_truth(song, P["edges"])
                L = P["L"]
                keep = tr["set"] != -2
                cls = np.where(tr["degr"] == "", "clean", np.where(tr["degr"] == "noisebeat", "noise", "ambiguous"))
                if fam == "G":
                    case_out.setdefault(layer, {})[song.name] = explicit_case_eval(song, P, tr)
                    continue
                n = int(keep.sum())
                rows["layer"] += [layer] * n
                rows["family"] += [fam] * n
                rows["song"] += [song.name] * n
                rows["cls"] += list(cls[keep])
                rows["truth"] += list(tr["set"][keep])
                rows["diatonic"] += list(tr["diatonic"][keep])
                rows["borrowed"] += list(tr["borrowed"][keep])
                rows["status"] += list(L.status[keep])
                rows["margin"] += list(L.margin[keep])
                truthT = np.where((tr["set"] >= 0)[:, None], G.TIERS[np.maximum(tr["set"], 0)], np.nan)
                kt = P["keypost"] @ G.KEY_TIER_MAT
                for m, Hm in P["segH"].items():
                    if m in P["weights"]:
                        tops.setdefault(m, []).append(G.top_of(P["weights"][m])[keep])
                    Hk = Hm[keep]
                    Tk = truthT[keep]
                    okc = (~np.isnan(Hk[:, 0])) & (~np.isnan(Tk[:, 0]))
                    cc = np.full(n, np.nan)
                    if okc.any():
                        cc[okc] = G.tier_concordance(Hk[okc], Tk[okc])
                    conc.setdefault(m, []).append(cc)
                    mae.setdefault(m, []).append(np.where(okc, np.nanmean(np.abs(Hk - Tk), axis=1), np.nan))
                    ht = np.full((n, 4), np.nan)
                    tidx = np.where((tr["set"] >= 0)[:, None], G.VOCAB.tier_index_first[np.maximum(tr["set"], 0)], -1)[keep]
                    for ti in range(4):
                        msk = (tidx == ti) & okc[:, None]
                        with np.errstate(invalid="ignore"):
                            ht[:, ti] = np.where(msk.any(1), np.nansum(np.where(msk, Hk, 0), 1) / np.maximum(msk.sum(1), 1), np.nan)
                    htier.setdefault(m, []).append(ht)
                    if m in P["weights"]:
                        Wm = P["weights"][m][keep]
                        noise_diag.setdefault(m, []).append(np.stack([G.entropy_bits(Wm), np.nanmax(Wm, 1) if Wm.size else np.zeros(0),
                                                                      G.rowcorr(np.nan_to_num(Hk), kt[keep])], axis=1))
                    else:
                        noise_diag.setdefault(m, []).append(np.stack([np.full(n, np.nan), np.full(n, np.nan), G.rowcorr(np.nan_to_num(Hk), kt[keep])], axis=1))
            print(f"  synthetic layer {layer} family {fam}: done ({time.perf_counter() - t_start:.0f}s)", flush=True)
    A = {k: np.array(v) for k, v in rows.items()}
    TOP = {m: np.concatenate(v) for m, v in tops.items()}
    CON = {m: np.concatenate(v) for m, v in conc.items()}
    MAE = {m: np.concatenate(v) for m, v in mae.items()}
    HT = {m: np.vstack(v) for m, v in htier.items()}
    ND = {m: np.vstack(v) for m, v in noise_diag.items()}
    return {"A": A, "TOP": TOP, "CON": CON, "MAE": MAE, "HT": HT, "ND": ND, "cases": case_out}


def explicit_case_eval(song, P, tr) -> Dict[str, Any]:
    L = P["L"]
    tops = {m: G.top_of(w) for m, w in P["weights"].items()}
    name = song.name
    out: Dict[str, Any] = {"local_status_counts": {G.STATUS_NAMES[s]: int(np.sum(L.status == s)) for s in (0, 1, 2)}}
    seg_ok = tr["set"] != -2

    def names(idx):
        return [G.VOCAB.names[k] if k >= 0 else "abstain" for k in idx]

    if name.startswith(("G1", "G2", "G7")):
        tgt = seg_ok & tr["borrowed"] & (tr["degr"] == "")
        base_ok = tgt & (tops["local"] == tr["set"])
        out["target_beats"] = int(tgt.sum())
        out["local_accuracy_on_targets"] = float(np.mean(tops["local"][tgt] == tr["set"][tgt])) if tgt.any() else None
        out["retention"] = {m: (float(np.mean(tp[base_ok] == tr["set"][base_ok])) if base_ok.any() else None) for m, tp in tops.items()}
        out["pass"] = {m: (r is None or r >= 1.0 - 1e-12) for m, r in out["retention"].items()}
    else:
        tgt = seg_ok & (tr["inst"] == song.meta["target"])
        out["target_beats"] = int(tgt.sum())
        out["truth"] = G.VOCAB.names[song.insts[song.meta["target"]].set_idx] if song.insts[song.meta["target"]].quality else "noise"
        out["top_chords"] = {m: names(tp[tgt]) for m, tp in tops.items()}
        out["local_status"] = [G.STATUS_NAMES[s] for s in L.status[tgt]]
        out["local_margin"] = [round(float(x), 4) for x in L.margin[tgt]]
        if name.startswith("G6"):
            Wl = {m: w[tgt] for m, w in P["weights"].items()}
            kt = (P["keypost"] @ G.KEY_TIER_MAT)[tgt]
            out["top_mass"] = {m: [None if np.isnan(x).all() else round(float(np.nanmax(x)), 3) for x in w] for m, w in Wl.items()}
            out["key_likeness"] = {m: [None if np.isnan(h[0]) else round(float(c), 3) for h, c in zip(P["segH"][m][tgt], G.rowcorr(np.nan_to_num(P["segH"][m][tgt]), kt))]
                                   for m in P["weights"]}
            out["pass"] = {m: bool(np.all(L.status[tgt] != G.CHORD)) for m in P["weights"]}
        else:
            truth = song.insts[song.meta["target"]].set_idx
            out["correct_share"] = {m: float(np.mean(tp[tgt] == truth)) for m, tp in tops.items()}
            if name.startswith("G3"):
                out["pass"] = {f"vocab_rep_b{b}": out["correct_share"][f"vocab_rep_b{b}"] >= 0.5 for b in G.BETAS}
            if name.startswith("G5"):
                out["pass"] = {f"b{b}": out["correct_share"][f"section_b{b}"] >= out["correct_share"][f"key_b{b}"] for b in G.BETAS}
    return out


def summarize_synthetic(S: Dict[str, Any]) -> Dict[str, Any]:
    A, TOP, CON, MAE, HT, ND = S["A"], S["TOP"], S["CON"], S["MAE"], S["HT"], S["ND"]
    base = TOP["local"]
    truth = A["truth"]
    out: Dict[str, Any] = {"by": {}, "net_fix_song_bootstrap": {}}
    fams = list(FAMILIES)
    for layer in ("T", "S"):
        for fam in fams + ["F1-F4"]:
            fm = (A["layer"] == layer) & (np.isin(A["family"], ["F1", "F2", "F2o", "F3", "F4"]) if fam == "F1-F4" else A["family"] == fam)
            for cls in ("clean", "ambiguous", "noise"):
                mk = fm & (A["cls"] == cls)
                if not mk.any():
                    continue
                key = f"{layer}|{fam}|{cls}"
                d: Dict[str, Any] = {"beats": int(mk.sum()), "status_share": {G.STATUS_NAMES[s]: float(np.mean(A["status"][mk] == s)) for s in (0, 1, 2)}, "methods": {}}
                for m in CON:
                    e: Dict[str, Any] = {}
                    if m in TOP and cls != "noise":
                        tp = TOP[m][mk]
                        tt = truth[mk]
                        ok = tp == tt
                        bok = base[mk] == tt
                        rel = np.array([(a >= 0 and (G.VOCAB.pitch_sets[a] <= G.VOCAB.pitch_sets[b] or G.VOCAB.pitch_sets[a] >= G.VOCAB.pitch_sets[b])) for a, b in zip(tp, tt)])
                        e.update({"top1": float(ok.mean()), "related": float(rel.mean()), "fix": float(np.mean(~bok & ok)), "harm": float(np.mean(bok & ~ok)),
                                  "net": float(np.mean(ok) - np.mean(bok))})
                        dia = A["diatonic"][mk]
                        for lab, sel in (("diatonic", dia), ("non_diatonic", ~dia)):
                            if sel.any():
                                e[f"fix_{lab}"] = float(np.mean((~bok & ok)[sel]))
                                e[f"harm_{lab}"] = float(np.mean((bok & ~ok)[sel]))
                                e[f"n_{lab}"] = int(sel.sum())
                        if cls == "clean":
                            ret = bok & ~dia
                            e["nondiatonic_retention"] = float(np.mean(ok[ret])) if ret.any() else None
                            e["nondiatonic_retention_n"] = int(ret.sum())
                    if cls != "noise":
                        e["concordance"] = float(np.nanmean(CON[m][mk]))
                        e["tier_MAE"] = float(np.nanmean(MAE[m][mk]))
                        e["H_by_truth_tier"] = [float(np.nanmean(HT[m][mk][:, i])) for i in range(4)]
                    else:
                        nd = ND[m][mk]
                        e["entropy_bits_mean"] = float(np.nanmean(nd[:, 0]))
                        e["top_mass_mean"] = float(np.nanmean(nd[:, 1]))
                        e["share_top_mass_ge_0.9"] = float(np.nanmean(nd[:, 1] >= 0.9)) if np.isfinite(nd[:, 1]).any() else None
                        e["key_likeness_mean"] = float(np.nanmean(nd[:, 2]))
                    d["methods"][m] = e
                out["by"][key] = d
    # song-level net fix on ambiguous beats, S layer, F1-F4 pooled
    mk = (A["layer"] == "S") & np.isin(A["family"], ["F1", "F2", "F2o", "F3", "F4"]) & (A["cls"] == "ambiguous")
    songs = np.unique(A["song"][mk])
    for m in TOP:
        if m == "local":
            continue
        per = []
        for s in songs:
            sm = mk & (A["song"] == s)
            per.append(np.mean(TOP[m][sm] == truth[sm]) - np.mean(base[sm] == truth[sm]))
        out["net_fix_song_bootstrap"][m] = bootstrap(np.array(per))
    # primary beta selection
    sel: Dict[str, Any] = {}
    for p in PRIORS_MAIN + PRIORS_ABL:
        cands = []
        for b in G.BETAS:
            m = f"{p}_b{b}"
            harm_ok = all(out["by"][f"S|{f}|clean"]["methods"][m]["harm"] <= 0.01 + 1e-12 for f in FAMILIES)
            rets = [out["by"][f"S|{f}|clean"]["methods"][m].get("nondiatonic_retention") for f in ("F2", "F2o", "F3", "F4")]
            ret_ok = all(r is None or r >= 0.98 - 1e-12 for r in rets)
            net = out["by"]["S|F1-F4|ambiguous"]["methods"][m]["net"]
            cands.append({"beta": b, "admissible": bool(harm_ok and ret_ok), "harm_ok": bool(harm_ok), "retention_ok": bool(ret_ok), "net_ambiguous_S": net,
                          "max_clean_harm": max(out["by"][f"S|{f}|clean"]["methods"][m]["harm"] for f in FAMILIES),
                          "min_nondiatonic_retention": min(r for r in rets if r is not None)})
        adm = [c for c in cands if c["admissible"]]
        if adm:
            best = sorted(adm, key=lambda c: (-c["net_ambiguous_S"], c["beta"]))[0]
            sel[p] = {"beta": best["beta"], "admissible": True, "candidates": cands}
        else:
            sel[p] = {"beta": 0.01, "admissible": False, "candidates": cands}
    out["primary_beta"] = sel
    return out


# ================================================================ stage 2: experiment 3 battery


def battery(cal, method_list) -> Dict[str, Any]:
    orig = E3.run_pipeline

    def patched(cens, t, beats, start, end, kappa, gamma, delta):
        P = orig(cens, t, beats, start, end, kappa, gamma, delta)
        mine = song_pipeline(cens, t, beats, cal, ctx={"key_shift": 1})
        n = len(start)
        for m in method_list:
            if m != "Dchord_Bfb_ref":
                P["notes"][m] = HM.aggregate(mine["segH"][m], P["coo"], n)
        out, diag = P["segm"], P["diag"]
        ref = np.where(diag["has_chord"][:, None], out["Fchord_D"], np.where(diag["informative"][:, None], out["B"], np.nan))
        P["notes"]["Dchord_Bfb_ref"] = HM.aggregate(ref, P["coo"], n)
        a, b = P["notes"]["local"], P["notes"]["Dchord_Bfb_ref"]
        both = ~np.isnan(a) & ~np.isnan(b)
        patched.maxdiff = max(patched.maxdiff, float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0)
        patched.nan_mismatch += int(np.sum(np.isnan(a) != np.isnan(b)))
        return P

    patched.maxdiff, patched.nan_mismatch = 0.0, 0
    saved = E3.ALL_METHODS
    E3.run_pipeline = patched
    E3.ALL_METHODS = list(method_list) + ["Dchord_Bfb_ref"]
    try:
        res = E3.synthetic_tests(G.KAPPA, G.GAMMA, 10.0)
    finally:
        E3.run_pipeline = orig
        E3.ALL_METHODS = saved
    fails = {m: sorted({f"{c['layer']}{c['case']}" for c in res["checks"] if c["method"] == m and not c["pass"]}) for m in E3.ALL_METHODS + list(method_list) + ["Dchord_Bfb_ref"]}
    return {"passed": res["passed"], "failures": {m: f for m, f in fails.items() if m in res["passed"]},
            "details": [c for c in res["checks"] if c["method"] in method_list],
            "local_vs_exp3_Dchord_Bfb_max_abs_diff": patched.maxdiff, "local_vs_exp3_nan_mismatch": patched.nan_mismatch}


# ================================================================ stage 3: real songs


def load_groups() -> Tuple[List[str], Dict[str, str], Dict[str, str]]:
    sel = json.loads((REPO / "data" / "dataset_selections.json").read_text())["songs"]
    songs = sorted(sel)
    g50 = {s: ("axis2_50" if sel[s]["axis2_ml"] else "excluded_13") for s in songs}
    sp = json.loads((HERE.parent / "axis1_chroma_evaluation" / "axis1_splits.json").read_text())
    g1 = {}
    for grp in ("dev", "holdout", "robustness"):
        for s in sp[grp]:
            g1[s] = grp
    return songs, g50, g1


def derangement(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def degrade(v: np.ndarray, j: int, label: int, kind: str, rng, n: int) -> np.ndarray:
    x = v[j].copy()
    tones = np.flatnonzero(G.CHORD_MASK[label])
    others = np.flatnonzero(~G.CHORD_MASK[label])
    if kind == "drop_tone":
        x[int(rng.choice(tones))] = x.min()
    elif kind == "foreign_tone":
        x[int(rng.choice(others))] = x.max()
    elif kind == "noise":
        x = x * np.exp(rng.normal(0, 0.6, 12))
    elif kind == "mix_other_beat":
        far = np.flatnonzero(np.abs(np.arange(n) - j) >= 8)
        j2 = int(rng.choice(far)) if far.size else j
        x = 0.5 * x / max(np.linalg.norm(x), 1e-12) + 0.5 * v[j2] / max(np.linalg.norm(v[j2]), 1e-12)
    return x / max(np.linalg.norm(x), 1e-12)


DEGR_REAL = ("drop_tone", "foreign_tone", "noise", "mix_other_beat")


def real_stage(cal, primary: Dict[str, float]) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    songs, g50, g1 = load_groups()
    rng_master = np.random.default_rng(SEED)
    # ---- pass 1: per-song vocabulary totals and quality sums (for placebos)
    print("stage 3: pass 1 (vocabulary totals)", flush=True)
    tot, qsum, cache = {}, {}, {}
    for s in songs:
        h, n = X2.load_song(s)
        t = h["chroma_frame_times_s"].astype(float)
        edges = M.beat_segments(t, h["beat_times_s"].astype(float))
        v = M.segment_mean_chroma(h["other_chroma_cens"].astype(float), t, edges)
        L = G.local_state(v)
        W0 = G.chord_weights(L)
        Wc = G.base_chord_weights_for_vocab(L, W0)
        tot[s] = (Wc.sum(0), float(np.sum(L.status == G.CHORD)))
        q: Dict[str, float] = {}
        for k in range(G.K):
            q[G.QUALITY_OF[k]] = q.get(G.QUALITY_OF[k], 0.0) + float(Wc[:, k].sum())
        qsum[s] = q
    perm = derangement(len(songs), SEED)
    other_of = {s: songs[perm[i]] for i, s in enumerate(songs)}
    allq = {}
    for q in qsum.values():
        for k, x in q.items():
            allq[k] = allq.get(k, 0.0) + x
    # ---- pass 2
    methods_note: Dict[str, List[np.ndarray]] = {}
    pcs, refs, grp50, grp1, durs, songcol = [], [], [], [], [], []
    stab: Dict[str, Dict[str, List[np.ndarray]]] = {k: {} for k in ("noise", "note_shift", "beat_shift")}
    beat_rows, note_rows, rec_rows = [], [], []
    seg_desc: Dict[str, Dict[str, List]] = {}
    verify = {"max_abs_diff_local_vs_exp3": 0.0, "nan_mismatch": 0, "flips_with_margin_ge_beta": 0}
    timings = []
    modulation = {}
    rec: Dict[str, List[np.ndarray]] = {}
    rec_meta: Dict[str, List] = {"song": [], "degr": [], "diatonic": [], "status": [], "label": []}
    examples_flip = []
    prim_methods = ["local"] + [f"{p}_b{primary[p]}" for p in PRIORS_MAIN] + [f"{p}_b{primary[PARENT[p]]}" for p in PRIORS_ABL + PLACEBOS_REAL] + ["nnls", "interval_huron", "tonnetz"]
    for si, s in enumerate(songs):
        h, n = X2.load_song(s)
        cens = h["other_chroma_cens"].astype(float)
        t = h["chroma_frame_times_s"].astype(float)
        beats = h["beat_times_s"].astype(float)
        st, en = n["start_time_s"].astype(float), n["end_time_s"].astype(float)
        pc = n["pitch_class"].astype(int)
        dur = n["duration_s"].astype(float)
        ow = other_of[s]
        qf = {k: allq[k] - qsum[s].get(k, 0.0) for k in allq}
        ctx = {"key_shift": 1 + seed_of("axis1gc:keyshift:" + s) % 11, "vocab_other": tot[ow], "qfreq": qf}
        tim: Dict[str, float] = {}
        tA = time.perf_counter()
        P = song_pipeline(cens, t, beats, cal, ctx=ctx, timing=tim)
        coo = HM.note_weights(P["edges"], st, en)
        notes = {m: HM.aggregate(Hs, coo, len(pc)) for m, Hs in P["segH"].items()}
        tim["note_aggregation_all_methods"] = time.perf_counter() - tA - sum(v for k, v in tim.items() if not k.startswith("prior_"))
        tim["song"] = s
        tim["segments"] = int(P["v"].shape[0])
        tim["notes"] = int(len(pc))
        timings.append(tim)
        L = P["L"]
        # verification against experiment 3's Dchord_Bfb
        ev = HM.evidence(P["v"])
        segm, diag = HM.segment_methods(P["v"], ev, G.KAPPA, G.GAMMA, 10.0)
        ref = np.where(diag["has_chord"][:, None], segm["Fchord_D"], np.where(diag["informative"][:, None], segm["B"], np.nan))
        refn = HM.aggregate(ref, coo, len(pc))
        both = ~np.isnan(refn[:, 0]) & ~np.isnan(notes["local"][:, 0])
        verify["max_abs_diff_local_vs_exp3"] = max(verify["max_abs_diff_local_vs_exp3"], float(np.max(np.abs(refn[both] - notes["local"][both]))) if both.any() else 0.0)
        verify["nan_mismatch"] += int(np.sum(np.isnan(refn[:, 0]) != np.isnan(notes["local"][:, 0])))
        prod = X2.production_vectors(cens, np.round(h["other_chroma_rank"].astype(float) * 11) / 11, t, float(h["estimated_tempo_bpm"]),
                                     h["global_chroma_rank"].astype(float), st, en)["prod_calibrated"]
        notes["prod_calibrated"] = prod
        dom = HM.dominant_segment(coo, len(pc))
        rt = G.VOCAB.tier_index_first[np.argmax(L.r, 1)][dom]
        for m, V in notes.items():
            methods_note.setdefault(m, []).append(V)
        pcs.append(pc)
        refs.append(rt)
        grp50 += [g50[s]] * len(pc)
        grp1 += [g1[s]] * len(pc)
        durs.append(dur)
        songcol += [s] * len(pc)
        # ---- segment-level description
        tops = {m: G.top_of(w) for m, w in P["weights"].items()}
        kmap = np.argmax(P["keypost"], 1)
        skmap = np.argmax(P["seckeypost"], 1)
        modulation[s] = {"section_vs_global_key_MAP_disagree": float(np.mean(kmap != skmap)),
                         "section_vs_global_scale_disagree": float(np.mean(np.any(G.SCALES[kmap] != G.SCALES[skmap], axis=1))),
                         "global_key_MAP_mode": M.key_name(int(np.bincount(kmap, minlength=24).argmax()))}
        mb = np.clip(np.searchsorted(MARGIN_EDGES, L.margin, side="right") - 1, 0, 3)
        kt = P["keypost"] @ G.KEY_TIER_MAT
        for m, tp in tops.items():
            d = seg_desc.setdefault(m, {k: [] for k in ("changed", "status", "mb", "diatonic", "quality", "switch", "flicker", "entropy", "keylike", "to_more_diatonic", "to_less_diatonic", "song")})
            ok = tp >= 0
            d["changed"].append((tp != tops["local"]) & ok)
            d["status"].append(L.status)
            d["mb"].append(mb)
            d["diatonic"].append(np.where(ok, G.OUT_FRAC[kmap, np.maximum(tp, 0)] == 0, False))
            d["quality"].append(np.array([G.QUALITY_OF[k] if k >= 0 else "abstain" for k in tp], dtype=object))
            d["switch"].append(np.array([np.mean(np.diff(tp) != 0)]) if tp.size > 1 else np.array([np.nan]))
            d["flicker"].append(np.array([np.mean((tp[2:] == tp[:-2]) & (tp[1:-1] != tp[:-2]))]) if tp.size > 2 else np.array([np.nan]))
            d["entropy"].append(G.entropy_bits(P["weights"][m]))
            d["keylike"].append(G.rowcorr(np.nan_to_num(P["segH"][m]), kt))
            of_new = G.OUT_FRAC[kmap, np.maximum(tp, 0)]
            of_old = G.OUT_FRAC[kmap, np.maximum(tops["local"], 0)]
            ch = (tp != tops["local"]) & ok
            d["to_more_diatonic"].append(ch & (of_new < of_old))
            d["to_less_diatonic"].append(ch & (of_new > of_old))
            d["song"].append(np.array([s] * tp.size, dtype=object))
            # guarantee check: a prior may flip the top chord only where margin < beta
            if "_b" in m:
                b = float(m.rsplit("_b", 1)[1])
                verify["flips_with_margin_ge_beta"] += int(np.sum(ch & (L.margin >= b + 1e-12)))
        for p in PRIORS_MAIN:
            m = f"{p}_b{primary[p]}"
            ch = np.flatnonzero((tops[m] != tops["local"]) & (tops[m] >= 0))
            for j in ch[:: max(1, len(ch) // 3 or 1)][:3]:
                examples_flip.append({"song": s, "method": m, "beat": int(j), "time_s": round(float(P["edges"][j]), 2), "status": G.STATUS_NAMES[int(L.status[j])],
                                      "margin": round(float(L.margin[j]), 4), "local": G.VOCAB.names[tops["local"][j]], "prior": G.VOCAB.names[tops[m][j]],
                                      "key_MAP": M.key_name(int(kmap[j])), "pen_local": round(float(P["pens"][p][j, tops["local"][j]]), 3),
                                      "pen_prior": round(float(P["pens"][p][j, tops[m][j]]), 3),
                                      "local_diatonic": bool(G.OUT_FRAC[kmap[j], tops["local"][j]] == 0), "prior_diatonic": bool(G.OUT_FRAC[kmap[j], tops[m][j]] == 0)})
        for j in range(P["v"].shape[0]):
            row = {"song": s, "beat": j, "start_s": round(float(P["edges"][j]), 3), "status": G.STATUS_NAMES[int(L.status[j])], "margin": round(float(L.margin[j]), 4),
                   "c_best": round(float(L.c[j].max()), 4), "Ic": round(float(L.Ic[j]), 4), "key_MAP": M.key_name(int(kmap[j])), "section_key_MAP": M.key_name(int(skmap[j]))}
            for m in prim_methods:
                if m in tops:
                    row[m] = G.VOCAB.names[tops[m][j]] if tops[m][j] >= 0 else ""
            beat_rows.append(row)
        # ---- stability (all methods; priors recomputed on perturbed input)
        rng = np.random.default_rng(seed_of("axis1gc:noise:" + s))
        noisy = cens * np.exp(rng.normal(0, NOISE_SIGMA, cens.shape))
        noisy /= np.clip(np.linalg.norm(noisy, axis=0, keepdims=True), 1e-12, None)
        PN = song_pipeline(noisy, t, beats, cal, ctx=ctx)
        notesN = {m: HM.aggregate(Hs, coo, len(pc)) for m, Hs in PN["segH"].items()}
        PB = song_pipeline(cens, t, beats + SHIFT_S, cal, ctx=ctx)
        cooB = HM.note_weights(PB["edges"], st, en)
        notesB = {m: HM.aggregate(Hs, cooB, len(pc)) for m, Hs in PB["segH"].items()}
        shifted = []
        for shv in (-SHIFT_S, SHIFT_S):
            cooS = HM.note_weights(P["edges"], st + shv, en + shv)
            shifted.append({m: HM.aggregate(Hs, cooS, len(pc)) for m, Hs in P["segH"].items()})
        for m in P["segH"]:
            for kind, others in (("noise", [notesN]), ("note_shift", shifted), ("beat_shift", [notesB])):
                for o in others:
                    a, b = notes[m], o[m]
                    bb = ~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0])
                    stab[kind].setdefault(m, []).append(np.abs(a[bb] - b[bb]).ravel())
        # ---- recovery proxy
        rr = np.random.default_rng(seed_of(f"axis1gc:{s}"))
        cand = np.flatnonzero((L.status == G.CHORD) & (L.c.max(1) >= 0.15))
        pick = np.sort(rr.choice(cand, size=min(30, cand.size), replace=False)) if cand.size else np.array([], dtype=int)
        lab0 = G.top_of(P["W0"])
        if pick.size:
            items, jj, kinds = [], [], []
            for j in pick:
                for kind in DEGR_REAL:
                    items.append(degrade(P["v"], int(j), int(lab0[j]), kind, rr, P["v"].shape[0]))
                    jj.append(int(j))
                    kinds.append(kind)
            Vd = np.array(items)
            jj = np.array(jj)
            Ld = G.local_state(Vd)
            W0d = G.chord_weights(Ld)
            labels = lab0[jj]
            Tl = G.TIERS[labels]
            res_m: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            res_m["local"] = (G.top_of(W0d), G.H_of(W0d))
            for p_, pen in P["pens"].items():
                for b in G.BETAS:
                    Wd = G.chord_weights(Ld, pen[jj], b)
                    res_m[f"{p_}_b{b}"] = (G.top_of(Wd), G.H_of(Wd))
            Wn = G.nnls_weights(Ld, G.nnls_codes(Vd, cal["nnls"]["lam"], cal["nnls"]["pf_single"]), W0d)
            res_m["nnls"] = (G.top_of(Wn), G.H_of(Wn))
            for kname, kern in G.KERNELS.items():
                res_m[kname] = (np.full(len(jj), -1), G.kernel_H(Vd, kern, cal["affine"][kname], Ld.Ic))
            for m, (tp, Hd) in res_m.items():
                okH = ~np.isnan(Hd[:, 0])
                cc = np.full(len(jj), np.nan)
                cc[okH] = G.tier_concordance(Hd[okH], Tl[okH])
                rec.setdefault(m + "|top1", []).append((tp == labels).astype(float))
                rec.setdefault(m + "|conc", []).append(cc)
            rec_meta["song"] += [s] * len(jj)
            rec_meta["degr"] += kinds
            rec_meta["diatonic"] += list(G.OUT_FRAC[kmap[jj], labels] == 0)
            rec_meta["status"] += list(Ld.status)
            rec_meta["label"] += list(labels)
            for i in range(len(jj)):
                r = {"song": s, "beat": int(jj[i]), "degradation": kinds[i], "pseudo_label": G.VOCAB.names[labels[i]], "label_diatonic": bool(G.OUT_FRAC[kmap[jj[i]], labels[i]] == 0),
                     "degraded_status": G.STATUS_NAMES[int(Ld.status[i])], "degraded_margin": round(float(Ld.margin[i]), 4)}
                for m in prim_methods:
                    if m in res_m and res_m[m][0][i] >= -1:
                        r[m] = G.VOCAB.names[res_m[m][0][i]] if res_m[m][0][i] >= 0 else ""
                rec_rows.append(r)
        # ---- note rows (archive)
        for i in range(len(pc)):
            row = {"song": s, "note_index": int(n["note_index"][i]), "start_s": round(float(st[i]), 3), "end_s": round(float(en[i]), 3), "dur": round(float(dur[i]), 3),
                   "pc": M.PC_NAMES[pc[i]], "status_dominant_beat": G.STATUS_NAMES[int(L.status[dom[i]])], "margin_dominant_beat": round(float(L.margin[dom[i]]), 4)}
            for m in prim_methods + ["prod_calibrated"]:
                x = notes[m][i, pc[i]]
                row[m] = None if np.isnan(x) else round(float(x), 4)
            note_rows.append(row)
        print(f"  [{si + 1}/{len(songs)}] {s}", flush=True)
    # ================= aggregate
    pc_all = np.concatenate(pcs)
    rt_all = np.vstack(refs)
    V = {m: np.vstack(v) for m, v in methods_note.items()}
    g50a, g1a, dur_all, song_all = np.array(grp50), np.array(grp1), np.concatenate(durs), np.array(songcol)
    res: Dict[str, Any] = {"verification": verify, "notes": int(pc_all.size), "songs": len(songs), "methods": {}, "by_group": {}, "by_duration": {},
                           "stability": {}, "segments": {}, "modulation": modulation, "placebo_pairs": {"vocab_other": other_of}}
    for m, arr in V.items():
        met = E3.metrics(arr, pc_all, rt_all)
        if m != "local":
            okb = ~np.isnan(arr[:, 0]) & ~np.isnan(V["local"][:, 0])
            dl = np.abs(arr[okb] - V["local"][okb])
            ds = np.abs(arr[okb, :][np.arange(okb.sum()), pc_all[okb]] - V["local"][okb, :][np.arange(okb.sum()), pc_all[okb]])
            met["mean_abs_dH_vs_local"] = float(dl.mean())
            met["share_notes_sung_dH_gt_0.1_vs_local"] = float(np.mean(ds > 0.1))
        res["methods"][m] = met
    main_set = prim_methods + ["prod_calibrated"]
    for gname, ga in (("axis2_50", g50a == "axis2_50"), ("excluded_13", g50a == "excluded_13"), ("dev", g1a == "dev"), ("holdout", g1a == "holdout"), ("robustness", g1a == "robustness")):
        res["by_group"][gname] = {m: E3.metrics(V[m][ga], pc_all[ga], rt_all[ga]) for m in main_set if m in V}
    edges_d = (0, 0.1, 0.2, 0.4, 0.8, np.inf)
    b = np.clip(np.searchsorted(edges_d, dur_all, side="right") - 1, 0, 4)
    for i in range(5):
        mk = b == i
        res["by_duration"][f"[{edges_d[i]:g},{edges_d[i + 1]:g})"] = {m: {"notes": int(mk.sum()), "coverage": float(np.mean(~np.isnan(V[m][mk, 0]))),
                                                                          "mean_H_sung": float(np.nanmean(V[m][mk][np.arange(mk.sum()), pc_all[mk]]))} for m in main_set if m in V}
    for kind, d in stab.items():
        res["stability"][kind] = {m: {"mean_abs_dH": float(np.mean(np.concatenate(v))), "p95_abs_dH": float(np.percentile(np.concatenate(v), 95))} for m, v in d.items()}
    for m, d in seg_desc.items():
        ch = np.concatenate(d["changed"])
        stt = np.concatenate(d["status"])
        mb_ = np.concatenate(d["mb"])
        qual = np.concatenate(d["quality"])
        e: Dict[str, Any] = {"change_rate_vs_local": float(ch.mean()),
                             "change_rate_by_status": {G.STATUS_NAMES[k]: float(ch[stt == k].mean()) if np.any(stt == k) else None for k in (0, 1)},
                             "change_rate_by_margin": {f"[{MARGIN_EDGES[i]:g},{MARGIN_EDGES[i + 1]:g})": float(ch[mb_ == i].mean()) for i in range(4)},
                             "diatonic_share_top": float(np.concatenate(d["diatonic"])[stt != G.INSUFF].mean()),
                             "switch_per_beat": float(np.nanmean(np.concatenate(d["switch"]))), "flicker_per_beat": float(np.nanmean(np.concatenate(d["flicker"]))),
                             "LOW_entropy_bits": float(np.nanmean(np.concatenate(d["entropy"])[stt == G.LOW])),
                             "LOW_key_likeness": float(np.nanmean(np.concatenate(d["keylike"])[stt == G.LOW])),
                             "CHORD_key_likeness": float(np.nanmean(np.concatenate(d["keylike"])[stt == G.CHORD])),
                             "changes_to_more_diatonic": int(np.concatenate(d["to_more_diatonic"]).sum()), "changes_to_less_diatonic": int(np.concatenate(d["to_less_diatonic"]).sum()),
                             "changes_total": int(ch.sum())}
        qs: Dict[str, int] = {}
        for q in qual[stt != G.INSUFF]:
            qs[q] = qs.get(q, 0) + 1
        tq = max(sum(qs.values()), 1)
        e["quality_share"] = {k: v / tq for k, v in sorted(qs.items(), key=lambda kv: -kv[1])[:8]}
        res["segments"][m] = e
    stt_all = np.concatenate(seg_desc["local"]["status"])
    mb_all = np.concatenate(seg_desc["local"]["mb"])
    res["segment_status_share"] = {G.STATUS_NAMES[k]: float(np.mean(stt_all == k)) for k in (0, 1, 2)}
    res["margin_bucket_share"] = {f"[{MARGIN_EDGES[i]:g},{MARGIN_EDGES[i + 1]:g})": float(np.mean(mb_all == i)) for i in range(4)}
    res["margin_bucket_share_by_status"] = {G.STATUS_NAMES[k]: {f"[{MARGIN_EDGES[i]:g},{MARGIN_EDGES[i + 1]:g})": float(np.mean(mb_all[stt_all == k] == i)) for i in range(4)} for k in (0, 1)}
    # ---- recovery proxy aggregation
    R_ = {k: np.concatenate(v) for k, v in rec.items()}
    meta = {k: np.array(v) for k, v in rec_meta.items()}
    rp: Dict[str, Any] = {"items": int(meta["song"].size), "beats": int(meta["song"].size // 4), "songs_with_items": int(np.unique(meta["song"]).size),
                          "degraded_status_share": {G.STATUS_NAMES[k]: float(np.mean(meta["status"] == k)) for k in (0, 1, 2)},
                          "label_diatonic_share": float(np.mean(meta["diatonic"])), "methods": {}, "contrasts": {}}
    songs_r = np.unique(meta["song"])

    def song_means(x, mask):
        return np.array([np.nanmean(x[mask & (meta["song"] == s_)]) if np.any(mask & (meta["song"] == s_)) else np.nan for s_ in songs_r])

    allm = np.ones(meta["song"].size, dtype=bool)
    splits = {"all": allm, "diatonic": meta["diatonic"].astype(bool), "non_diatonic": ~meta["diatonic"].astype(bool),
              **{f"degr:{k}": meta["degr"] == k for k in DEGR_REAL}, "status:CHORD": meta["status"] == G.CHORD, "status:LOW": meta["status"] == G.LOW}
    mnames = sorted({k.split("|")[0] for k in R_})
    for m in mnames:
        e = {}
        for sp, mk in splits.items():
            e[sp] = {"top1": float(np.nanmean(R_[m + "|top1"][mk])) if mk.any() else None, "concordance": float(np.nanmean(R_[m + "|conc"][mk])) if mk.any() else None,
                     "n": int(mk.sum())}
            if m != "local" and mk.any():
                bok = R_["local|top1"][mk] == 1
                ok = R_[m + "|top1"][mk] == 1
                e[sp]["fix"] = float(np.mean(~bok & ok))
                e[sp]["harm"] = float(np.mean(bok & ~ok))
        rp["methods"][m] = e
    for p in PRIORS_MAIN + ["section_W8", "section_W32", "section_key", "vocab_R0"]:
        base_p = PARENT.get(p, p)
        for b in G.BETAS:
            m = f"{p}_b{b}"
            con: Dict[str, Any] = {}
            plac = ["key_shift"] if base_p == "key" or p == "section_key" else ["vocab_other", "quality"]
            for sp in ("all", "diatonic", "non_diatonic"):
                mk = splits[sp]
                d_loc = song_means(R_[m + "|top1"], mk) - song_means(R_["local|top1"], mk)
                con[sp] = {"vs_local_top1": bootstrap(d_loc)}
                dc = song_means(R_[m + "|conc"], mk) - song_means(R_["local|conc"], mk)
                con[sp]["vs_local_concordance"] = bootstrap(dc)
                for pl in plac:
                    d_pl = song_means(R_[m + "|top1"], mk) - song_means(R_[f"{pl}_b{b}|top1"], mk)
                    con[sp][f"vs_{pl}_top1"] = bootstrap(d_pl)
            rp["contrasts"][m] = con
    res["recovery"] = rp
    tm = {k: float(np.mean([x[k] for x in timings])) for k in timings[0] if k != "song"}
    tmax = {k: float(np.max([x[k] for x in timings])) for k in timings[0] if k not in ("song", "segments", "notes")}
    res["timing_mean_per_song"] = tm
    res["timing_max_per_song"] = tmax
    # examples: largest sung-H changes vs local (notes >= 0.2 s)
    ex: Dict[str, List[Dict[str, Any]]] = {}
    for m in [f"{p}_b{primary[p]}" for p in PRIORS_MAIN] + ["nnls", "interval_huron", "tonnetz"]:
        rows_m = [r for r in note_rows if r["dur"] >= 0.2 and r[m] is not None and r["local"] is not None]
        rows_m.sort(key=lambda r: -abs(r[m] - r["local"]))
        seen, pick_ = set(), []
        for r in rows_m:
            if r["song"] in seen:
                continue
            seen.add(r["song"])
            pick_.append({k: r[k] for k in ("song", "start_s", "end_s", "dur", "pc", "status_dominant_beat", "margin_dominant_beat", "local", m, "prod_calibrated")})
            if len(pick_) == 6:
                break
        ex[f"largest_sung_dH:{m}"] = pick_
    ex["prior_flips_sample"] = examples_flip
    res["examples"] = ex
    return res, note_rows, beat_rows, rec_rows


# ================================================================ main


def write_gz_csv(path: Path, rows: List[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with gzip.open(path, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return sha256_file(path)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return None if not np.isfinite(v) else v
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def main() -> int:
    t_all = time.perf_counter()
    songs, _, _ = load_groups()
    src = sorted([MAIN / s / f for s in songs for f in ("harmony.npz", "notes.npz")])
    before = {str(p.relative_to(REPO)): sha256_file(p) for p in src}
    code = {str(p.relative_to(REPO)): sha256_file(p) for p in [HERE / "global_context_model.py", HERE / "synthetic_songs.py", Path(__file__).resolve(),
                                                                 X2_DIR / "chord_model.py", X2_DIR / "synthetic_audio.py", X2_DIR / "axis1_chord_compatibility.py",
                                                                 X3_DIR / "hybrid_model.py", X3_DIR / "axis1_hybrid.py", REPO / "backend" / "harmony.py"]}
    kappa3 = json.loads((X3_DIR / "results.json").read_text())["threshold_study"]["kappa"]
    assert abs(kappa3 - G.KAPPA) < 1e-15, "kappa differs from experiment 3"
    t0 = time.perf_counter()
    cal = calibrate()
    t_cal = time.perf_counter() - t0
    print(f"calibration: affine {cal['affine']}  nnls {cal['nnls']}  ({t_cal:.0f}s)", flush=True)
    t0 = time.perf_counter()
    S = synthetic_stage(cal)
    syn = summarize_synthetic(S)
    t_syn = time.perf_counter() - t0
    primary = {p: syn["primary_beta"][p]["beta"] for p in PRIORS_MAIN + PRIORS_ABL}
    print("primary beta:", {p: (v["beta"], v["admissible"]) for p, v in syn["primary_beta"].items()}, flush=True)
    t0 = time.perf_counter()
    blist = ["local", "nnls", "interval_huron", "tonnetz"] + [f"{p}_b{b}" for p in PRIORS_MAIN + PRIORS_ABL for b in G.BETAS]
    bat = battery(cal, blist)
    t_bat = time.perf_counter() - t0
    print("battery local vs exp3 Dchord_Bfb max diff:", bat["local_vs_exp3_Dchord_Bfb_max_abs_diff"], flush=True)
    t0 = time.perf_counter()
    real, note_rows, beat_rows, rec_rows = real_stage(cal, primary)
    t_real = time.perf_counter() - t0
    after = {str(p.relative_to(REPO)): sha256_file(p) for p in src}
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    arch = {"note_level.csv.gz": write_gz_csv(ARCHIVE / "note_level.csv.gz", note_rows),
            "beat_level.csv.gz": write_gz_csv(ARCHIVE / "beat_level.csv.gz", beat_rows),
            "recovery_items.csv.gz": write_gz_csv(ARCHIVE / "recovery_items.csv.gz", rec_rows)}
    # synthetic per-beat table (archive)
    A = S["A"]
    syn_rows = []
    for i in range(A["song"].size):
        r = {"layer": A["layer"][i], "family": A["family"][i], "song": A["song"][i], "cls": A["cls"][i], "truth": G.VOCAB.names[A["truth"][i]] if A["truth"][i] >= 0 else "noise",
             "diatonic": bool(A["diatonic"][i]), "status": G.STATUS_NAMES[int(A["status"][i])], "margin": round(float(A["margin"][i]), 4)}
        for m in ["local", "nnls"] + [f"{p}_b{primary[p]}" for p in PRIORS_MAIN]:
            k = S["TOP"][m][i]
            r[m] = G.VOCAB.names[k] if k >= 0 else ""
        syn_rows.append(r)
    arch["synthetic_beats.csv.gz"] = write_gz_csv(ARCHIVE / "synthetic_beats.csv.gz", syn_rows)
    # verbose per-check / per-flip lists go to the archive; a 40-row sample stays in results.json
    flips = real["examples"]["prior_flips_sample"]
    with gzip.open(ARCHIVE / "details.json.gz", "wt") as fh:
        json.dump(jsonable({"battery_details": bat["details"], "prior_flips_sample_full": flips}), fh)
    arch["details.json.gz"] = sha256_file(ARCHIVE / "details.json.gz")
    real["examples"]["prior_flips_sample"] = flips[:: max(1, len(flips) // 40)][:40]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        commit = None
    R = {"experiment": "axis1_global_context", "created_utc": datetime.now(timezone.utc).isoformat(), "scope": "exploratory; in-corpus; no labels",
         "provenance": {"git_commit": commit, "python": platform.python_version(), "numpy": np.__version__, "code_sha256": code,
                        "archive_sha256": {f"data/experiment_archives/axis1_global_context/{k}": v for k, v in arch.items()}},
         "verification": {"source_files_unchanged": before == after, "source_files": len(before), "real": real["verification"],
                          "battery_local_vs_exp3_Dchord_Bfb_max_abs_diff": bat["local_vs_exp3_Dchord_Bfb_max_abs_diff"],
                          "battery_nan_mismatch": bat["local_vs_exp3_nan_mismatch"]},
         "settings": {"gamma": G.GAMMA, "kappa": G.KAPPA, "tau": G.TAU, "tau_key": G.TAU_KEY, "R": G.R_NB, "betas": G.BETAS, "W_section": G.W_SECTION,
                      "N0": [G.N0_GLOBAL, G.N0_SECTION, G.N0_REP], "rep": {"offsets": G.REP_OFFSETS, "min_sep": G.REP_MIN_SEP, "top": G.REP_TOP},
                      "K_huron": G.K_HURON, "K_tonnetz": G.K_TONNETZ},
         "calibration": cal, "synthetic": syn, "explicit_cases": S["cases"], "battery": {k: v for k, v in bat.items() if k != "details"},
         "real": real, "primary_beta": primary,
         "seconds": {"calibration": t_cal, "synthetic": t_syn, "battery": t_bat, "real": t_real, "total": time.perf_counter() - t_all}}
    (HERE / "results.json").write_text(json.dumps(jsonable(R), indent=1) + "\n")
    print(f"done in {time.perf_counter() - t_all:.0f}s; sources unchanged: {before == after}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
