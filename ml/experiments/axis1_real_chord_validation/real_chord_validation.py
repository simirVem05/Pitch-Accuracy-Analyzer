"""
Axis 1 Experiment 5 — real-song chord accuracy against independent (Hooktheory, unverified) labels.

Reads annotation CSVs in the template format only (validate_annotations.py), so listener-verified
annotations can be added with --annotations. Nothing here is tuned on the labels (protocol.md).

Usage, from the repo root:
    venv/bin/python -I ml/experiments/axis1_real_chord_validation/real_chord_validation.py [--annotations extra.csv ...] [--no-hooktheory]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXP = HERE.parent
for p in (HERE, EXP / "axis1_global_context", EXP / "axis1_chord_compatibility", EXP / "axis1_hybrid_chroma_chords", REPO / "backend"):
    sys.path.insert(0, str(p))
warnings.filterwarnings("ignore", message=r".*encountered in matmul")
warnings.filterwarnings("ignore", message=r"Mean of empty slice")

import validate_annotations as VA  # noqa: E402
import global_context_model as G  # noqa: E402
import chord_model as M  # noqa: E402
import hybrid_model as HM  # noqa: E402
import axis1_chord_compatibility as X2  # noqa: E402

MAIN = REPO / "data" / "main_data"
ARCH = REPO / "data" / "experiment_archives" / "axis1_real_chord_validation"
HOOK_CSV = ARCH / "hooktheory_aligned.csv"
SEED = 20261128
VOC = G.VOCAB
K = G.K
SET_INDEX = {s: k for k, s in enumerate(VOC.pitch_sets)}
METHODS = {"A": (None, 0.0), "B0": ("rep", 0.0), "B": ("rep", 0.04),
           "rep_b0.01": ("rep", 0.01), "rep_b0.02": ("rep", 0.02), "rep_b0.08": ("rep", 0.08),
           "vocab_b0.04": ("vocab", 0.04), "section_b0.04": ("section", 0.04), "key_b0.01": ("key", 0.01)}
GAMMAS = (0.05, 0.075, 0.10, 0.125, 0.15, 0.20)
MARGIN_EDGES = (0.0, 0.01, 0.02, 0.04, np.inf)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def bootstrap(x, n=10000, seed=SEED):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return [None, None, None]
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, x.size, (n, x.size))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def auroc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return None
    r = np.argsort(np.argsort(score, kind="mergesort"), kind="mergesort").astype(float)
    # average ranks for ties
    order = np.argsort(score, kind="mergesort")
    s_sorted = score[order]
    ranks = np.empty(score.size)
    i = 0
    while i < score.size:
        j = i
        while j + 1 < score.size and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    npos, nneg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


# ------------------------------------------------------------------ chords and labels


def set_name(k: int) -> str:
    return "abstain" if k < 0 else VOC.names[k]


def members(k: int):
    return VOC.members[k] if k >= 0 else []


def scale_with_leading(key):
    if key is None:
        return None
    root, mode, sc = key
    return frozenset(sc | ({(root + 11) % 12} if mode in ("minor", "aeolian") else set()))


def confusion(pred: int, lab: Dict) -> str:
    if pred < 0:
        return "abstain"
    P = VOC.pitch_sets[pred]
    T, r = lab["pcs"], lab["root"]
    if P == T:
        return "correct"
    proots = {rr for _, rr in members(pred)}
    pq = {q for q, _ in members(pred)}
    tq = lab["quality"]
    same_root = r in proots
    if same_root and len(P) == len(T) and len(P ^ T) == 2 and {(r + 3) % 12, (r + 4) % 12} <= (P ^ T):
        return "major_vs_minor_third"
    if same_root and len(P ^ T) == 1 and (P < T or T < P):
        return "triad_vs_seventh"
    if same_root and (("power" in pq and tq in ("sus2", "sus4")) or (tq == "power" and pq & {"sus2", "sus4"})):
        return "sus_vs_power"
    if not same_root and len(P & T) >= 2 and any((rr - r) % 12 in (3, 9) for rr in proots) and len(P) == 3 and len(T) == 3:
        return "relative_major_minor"
    if P < T and r not in P:
        return "missing_root_subset"
    if P < T or T < P:
        return "other_subset_superset"
    if any((rr - r) % 12 in (5, 7) for rr in proots):
        return "root_fourth_fifth_away"
    return "shares_ge2" if len(P & T) >= 2 else "shares_le1"


def load_labels(paths: List[Path]) -> Tuple[Dict[str, List[Dict]], Dict[str, Any]]:
    by_song: Dict[str, List[Dict]] = {}
    info: Dict[str, Any] = {"files": {}, "excluded_rows": {"unsure": 0, "X": 0}, "rows": 0}
    for p in paths:
        rows, errs = VA.validate(p)
        if errs:
            raise SystemExit(f"{p}: {len(errs)} validation errors, first: {errs[0]}")
        info["files"][str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)] = {"sha256": sha256(p), "rows": len(rows)}
        for r in rows:
            if r["uncertainty"] == "unsure":
                info["excluded_rows"]["unsure"] += 1
                continue
            if r["chord"]["kind"] == "X":
                info["excluded_rows"]["X"] += 1
                continue
            ch = r["chord"]
            oov_name = None
            if r["source"] == "hooktheory" and "name=" in r["original_label"]:
                oov_name = r["original_label"].split("name=")[1]
            lab = {"start": r["start"], "end": r["end"], "kind": ch["kind"], "pcs": ch["pcs"], "root": ch["root"], "quality": ch["quality"],
                   "name": ch["name"], "label": r["chord_label"], "original": r["original_label"], "oov_name": oov_name,
                   "set_idx": SET_INDEX.get(ch["pcs"], -1) if ch["kind"] == "chord" and len(ch["pcs"]) >= 2 else -1,
                   "single_pc": ch["kind"] == "chord" and len(ch["pcs"]) < 2, "key": r["key_parsed"], "key_str": r["key"],
                   "group": (r["source"], r["annotator"], r["segment_id"]), "source": r["source"]}
            by_song.setdefault(r["song_id"], []).append(lab)
            info["rows"] += 1
    return by_song, info


def segment_labels(edges: np.ndarray, labs: List[Dict]) -> List[Dict]:
    """Per beat segment: status in {label, boundary, disputed, unannotated} + the chosen label (protocol.md)."""
    out = []
    groups: Dict[Tuple, List[Dict]] = {}
    for l in labs:
        groups.setdefault(l["group"], []).append(l)
    for j in range(len(edges) - 1):
        a, b = float(edges[j]), float(edges[j + 1])
        d = b - a
        per = []
        for g, ls in groups.items():
            ov = [(min(b, l["end"]) - max(a, l["start"]), l) for l in ls if l["end"] > a and l["start"] < b]
            cov = sum(o for o, _ in ov) / d
            if cov < 0.5:
                continue
            dom = [l for o, l in ov if o >= 0.5 * d]
            per.append((g, dom[0] if dom else None, cov))
        if not per:
            out.append({"status": "unannotated"})
            continue
        chords = [l for _, l, _ in per if l is not None]
        if not chords:
            out.append({"status": "boundary", "n_tabs": len(per)})
            continue
        sets = {l["pcs"] if l["kind"] == "chord" else frozenset({"N"}) for l in chords}
        if len(sets) > 1:
            out.append({"status": "disputed", "labels": chords, "n_tabs": len(per)})
            continue
        out.append({"status": "label", "label": chords[0], "n_tabs": len(per), "agree_tabs": len(chords)})
    return out


# ------------------------------------------------------------------ methods


def weights_explicit(L: G.Local, pen: np.ndarray, beta: float) -> np.ndarray:
    """Same rule as global_context_model.chord_weights but with no beta == 0 short-cut (implementation check)."""
    n = L.r.shape[0]
    Wt = np.full((n, K), np.nan)
    ch = L.status == G.CHORD
    x = np.where(L.S[ch], np.maximum(L.c[ch] - beta * pen[ch], 0.0), 0.0)
    Wt[ch] = x / np.clip(x.sum(1, keepdims=True), 1e-300, None)
    lo = L.status == G.LOW
    z = (L.r[lo] - beta * pen[lo]) / G.TAU
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    Wt[lo] = e / e.sum(1, keepdims=True)
    return Wt


def rankings(Wt: np.ndarray, adj: np.ndarray, k: int = 5) -> np.ndarray:
    top = G.top_of(Wt)
    order = np.argsort(-adj, axis=1)
    out = np.full((Wt.shape[0], k), -1)
    for i in range(Wt.shape[0]):
        if top[i] < 0:
            continue
        rest = [x for x in order[i] if x != top[i]][: k - 1]
        out[i] = [top[i]] + rest
    return out


def song_methods(song: str) -> Dict[str, Any]:
    h, n = X2.load_song(song)
    with np.load(MAIN / song / "harmony.npz", allow_pickle=False) as z:
        tuning = float(z["tuning_offset_semitones"])
    t = h["chroma_frame_times_s"].astype(float)
    beats = h["beat_times_s"].astype(float)
    cens = h["other_chroma_cens"].astype(float)
    edges = M.beat_segments(t, beats)
    v = M.segment_mean_chroma(cens, t, edges)
    dur = np.diff(edges)
    L = G.local_state(v)
    W0 = G.chord_weights(L)
    Wc = G.base_chord_weights_for_vocab(L, W0)
    pens = {"rep": G.pen_repetition(v, Wc, L), "vocab": G.pen_vocab(Wc, L), "section": G.pen_vocab(Wc, L, W=G.W_SECTION, N0=G.N0_SECTION),
            "key": G.pen_key(v, dur)[0]}
    W, RK = {}, {}
    for m, (p, b) in METHODS.items():
        if p is None:
            W[m] = W0
            RK[m] = rankings(W0, L.r)
        else:
            W[m] = weights_explicit(L, pens[p], b)
            RK[m] = rankings(W[m], L.r - b * pens[p])
    # implementation checks
    ev = HM.evidence(v)
    segm, diag = HM.segment_methods(v, ev, G.KAPPA, G.GAMMA, 10.0)
    ref = np.where(diag["has_chord"][:, None], segm["Fchord_D"], np.where(diag["informative"][:, None], segm["B"], np.nan))
    HA = G.H_of(W0)
    ok = ~np.isnan(ref[:, 0])
    chk = {"A_vs_exp3_Dchord_Bfb_max_abs_dH": float(np.max(np.abs(ref[ok] - HA[ok]))) if ok.any() else 0.0,
           "A_vs_exp3_nan_mismatch": int(np.sum(np.isnan(ref[:, 0]) != np.isnan(HA[:, 0]))),
           "B0_vs_A_max_abs_weight": float(np.nanmax(np.abs(W["B0"] - W0))) if np.isfinite(W0).any() else 0.0,
           "B0_vs_A_top_mismatch": int(np.sum(G.top_of(W["B0"]) != G.top_of(W0))),
           "B_vs_exp4_chord_weights_max_abs": float(np.nanmax(np.abs(W["B"] - G.chord_weights(L, pens["rep"], 0.04))))}
    post = np.exp((L.r - L.r.max(1, keepdims=True)) / G.TAU)
    post = post / post.sum(1, keepdims=True)
    return {"h": h, "n": n, "edges": edges, "v": v, "dur": dur, "L": L, "W": W, "RK": RK, "pens": pens, "chk": chk, "post_top": post.max(1),
            "tuning": tuning, "cens": cens, "t": t}


# ------------------------------------------------------------------ main evaluation


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", nargs="*", default=[])
    ap.add_argument("--no-hooktheory", action="store_true")
    args = ap.parse_args()
    t_all = time.perf_counter()
    paths = ([] if args.no_hooktheory else [HOOK_CSV]) + [Path(a).resolve() for a in args.annotations]
    labels, linfo = load_labels(paths)
    songs = sorted(labels)
    src = sorted(MAIN / s / f for s in songs for f in ("harmony.npz", "notes.npz"))
    before = {str(p.relative_to(REPO)): sha256(p) for p in src}
    seg_rows: List[Dict[str, Any]] = []
    note_rows: List[Dict[str, Any]] = []
    checks = {}
    agree = {"segments_multi_tab": 0, "exact_set_agree": 0, "root_agree": 0, "jaccard": [], "disputed": 0}
    per_song_meta = {}
    edge_audit = {}
    for s in songs:
        S = song_methods(s)
        checks[s] = S["chk"]
        L, edges = S["L"], S["edges"]
        slabs = segment_labels(edges, labels[s])
        # edge audit: label change times vs nearest segment edge
        ch_times = sorted({round(l["start"], 3) for l in labels[s]} | {round(l["end"], 3) for l in labels[s]})
        dist = [float(np.min(np.abs(edges - x))) for x in ch_times]
        edge_audit[s] = {"label_boundaries": len(ch_times), "median_dist_to_segment_edge_s": float(np.median(dist)) if dist else None,
                         "share_within_0.1s": float(np.mean(np.array(dist) <= 0.1)) if dist else None,
                         "beats_saved": int(S["h"]["beat_times_s"].size), "beat_span_s": [float(S["h"]["beat_times_s"][0]), float(S["h"]["beat_times_s"][-1])] if S["h"]["beat_times_s"].size else None,
                         "median_segment_s": float(np.median(S["dur"]))}
        # multi-tab agreement
        for x in slabs:
            if x["status"] == "disputed":
                agree["disputed"] += 1
                agree["segments_multi_tab"] += 1
                a, b = x["labels"][0], x["labels"][1]
                agree["root_agree"] += int(a["root"] == b["root"])
                agree["jaccard"].append(len(a["pcs"] & b["pcs"]) / max(len(a["pcs"] | b["pcs"]), 1))
            elif x["status"] == "label" and x.get("agree_tabs", 1) >= 2:
                agree["segments_multi_tab"] += 1
                agree["exact_set_agree"] += 1
                agree["root_agree"] += 1
                agree["jaccard"].append(1.0)
        # recurring / one-off and keys
        lab_sets = [x["label"]["pcs"] for x in slabs if x["status"] == "label" and x["label"]["kind"] == "chord"]
        cnt: Dict[frozenset, int] = {}
        for z in lab_sets:
            cnt[z] = cnt.get(z, 0) + 1
        nlab = max(len(lab_sets), 1)
        keys = [x["label"]["key_str"] for x in slabs if x["status"] == "label" and x["label"]["key_str"]]
        main_key = max(set(keys), key=keys.count) if keys else ""
        key_change_idx = [j for j in range(1, len(slabs)) if slabs[j]["status"] == "label" and slabs[j - 1]["status"] == "label"
                          and slabs[j]["label"]["key_str"] != slabs[j - 1]["label"]["key_str"]]
        per_song_meta[s] = {"keys": sorted(set(keys)), "main_key": main_key, "key_changes_on_timeline": len(key_change_idx)}
        # notes, compatibility (computed below), production
        n = S["n"]
        st, en = n["start_time_s"].astype(float), n["end_time_s"].astype(float)
        pcn = n["pitch_class"].astype(int)
        prod = X2.production_vectors(S["cens"], np.round(S["h"]["other_chroma_rank"].astype(float) * 11) / 11, S["t"], float(S["h"]["estimated_tempo_bpm"]),
                                     S["h"]["global_chroma_rank"].astype(float), st, en)["prod_calibrated"]
        tops = {m: G.top_of(w) for m, w in S["W"].items()}
        Hseg = {m: G.H_of(w) for m, w in S["W"].items()}
        Href = np.full((len(slabs), 12), np.nan)
        ref_kind = np.array([""] * len(slabs), dtype=object)
        for j, x in enumerate(slabs):
            row: Dict[str, Any] = {"song": s, "seg": j, "t0": float(edges[j]), "t1": float(edges[j + 1]), "dur": float(S["dur"][j]), "label_status": x["status"]}
            row.update({"status": G.STATUS_NAMES[int(L.status[j])], "r_best": float(L.r[j].max()), "c_best": float(L.c[j].max()), "margin": float(L.margin[j]),
                        "post_top": float(S["post_top"][j]), "Ic": float(L.Ic[j])})
            for m in METHODS:
                row[f"top_{m}"] = int(tops[m][j])
                row[f"rank_{m}"] = [int(q) for q in S["RK"][m][j]]
            if x["status"] == "label":
                lab = x["label"]
                row.update({"label": lab["name"], "label_raw": lab["label"], "label_original": lab["original"], "label_kind": lab["kind"],
                            "label_root": lab["root"], "label_quality": lab["quality"], "label_set_idx": lab["set_idx"], "label_single_pc": lab["single_pc"],
                            "label_pcs": sorted(lab["pcs"]) if lab["kind"] == "chord" else [], "label_oov_name": lab["oov_name"], "n_tabs": x["n_tabs"],
                            "key": lab["key_str"]})
                sc = scale_with_leading(lab["key"])
                row["diatonic"] = None if sc is None or lab["kind"] != "chord" else bool(lab["pcs"] <= sc)
                if lab["kind"] == "chord" and not lab["single_pc"]:
                    c_ = cnt.get(lab["pcs"], 0)
                    row["recurrence"] = "one_off" if (c_ <= 2 and c_ / nlab <= 0.03) else ("recurring" if c_ / nlab >= 0.10 else "intermediate")
                row["near_key_change"] = bool(any(abs(j - q) <= 8 for q in key_change_idx)) or (bool(main_key) and lab["key_str"] != main_key)
                if lab["kind"] == "chord" and lab["quality"]:
                    Href[j] = M.tier_vector(M.TIERS[lab["quality"]], lab["root"])
                    ref_kind[j] = "quality"
                elif lab["kind"] == "chord" and lab["set_idx"] >= 0:
                    Href[j] = G.TIERS[lab["set_idx"]]
                    ref_kind[j] = "set_only"
            row["seg_chroma_top"] = [[M.PC_NAMES[q], round(float(S["v"][j, q]), 3)] for q in np.argsort(-S["v"][j])[:5]]
            seg_rows.append(row)
        # note-level compatibility
        coo = HM.note_weights(edges, st, en)
        ni, si, ov = coo
        good = ~np.isnan(Href[:, 0])
        for i in range(len(pcn)):
            mk = ni == i
            segs, ovs = si[mk], ov[mk]
            d_ = en[i] - st[i]
            if d_ <= 0:
                continue
            g = good[segs]
            if ovs[g].sum() < 0.8 * d_ - 1e-9:
                continue
            w = ovs[g] / ovs[g].sum()
            sg = segs[g]
            hr = (w[:, None] * Href[sg]).sum(0)
            rec = {"song": s, "note_index": int(n["note_index"][i]), "start": float(st[i]), "end": float(en[i]), "dur": float(d_), "pc": int(pcn[i]),
                   "H_ref_sung": float(hr[pcn[i]]), "n_label_sets": len({seg_rows[-len(slabs) + q]["label"] for q in sg}),
                   "ref_kind": "set_only" if any(ref_kind[q] == "set_only" for q in sg) else "quality",
                   "prod": float(prod[i, pcn[i]]), "dominant_seg": int(sg[np.argmax(w)])}
            for m in ("A", "B"):
                Hm = Hseg[m][sg]
                okm = ~np.isnan(Hm[:, 0])
                if not okm.any():
                    rec[f"H_{m}_sung"] = None
                    continue
                ww = w[okm] / w[okm].sum()
                hp = (ww[:, None] * Hm[okm]).sum(0)
                rec[f"H_{m}_sung"] = float(hp[pcn[i]])
                rec[f"H_{m}_mae12"] = float(np.mean(np.abs(hp - hr)))
                dom = int(sg[np.argmax(w)])
                rec[f"chord_wrong_{m}"] = bool(tops[m][dom] != seg_rows[-len(slabs) + dom]["label_set_idx"])
            rec["ref_tier_sung"] = int(np.argmin(np.abs(np.array(M.TIER_VALUES_LINEAR) - hr[pcn[i]]))) if rec["n_label_sets"] == 1 else None
            note_rows.append(rec)
        print(f"  {s}: segments {len(slabs)}, labelled {sum(x['status'] == 'label' for x in slabs)}, notes {sum(1 for r in note_rows if r['song'] == s)}", flush=True)
    after = {str(p.relative_to(REPO)): sha256(p) for p in src}
    res = analyze(seg_rows, note_rows)
    res["inter_annotation"] = {"segments_with_2plus_tabs": agree["segments_multi_tab"], "exact_set_agreement": (agree["exact_set_agree"] / agree["segments_multi_tab"]) if agree["segments_multi_tab"] else None,
                               "root_agreement": (agree["root_agree"] / agree["segments_multi_tab"]) if agree["segments_multi_tab"] else None,
                               "mean_jaccard": float(np.mean(agree["jaccard"])) if agree["jaccard"] else None, "disputed_segments": agree["disputed"]}
    res["edge_audit"] = edge_audit
    res["song_keys"] = per_song_meta
    ARCH.mkdir(parents=True, exist_ok=True)
    arch = {}
    for name, rows in (("segments.csv.gz", seg_rows), ("notes.csv.gz", note_rows)):
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with gzip.open(ARCH / name, "wt", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
        arch[name] = sha256(ARCH / name)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        commit = None
    code = {str(p.relative_to(REPO)): sha256(p) for p in [Path(__file__).resolve(), HERE / "validate_annotations.py", HERE / "prepare_hooktheory.py",
                                                         EXP / "axis1_global_context" / "global_context_model.py", EXP / "axis1_chord_compatibility" / "chord_model.py",
                                                         EXP / "axis1_hybrid_chroma_chords" / "hybrid_model.py"]}
    R = {"experiment": "axis1_real_chord_validation", "created_utc": datetime.now(timezone.utc).isoformat(),
         "reference_status": "Hooktheory crowd-sourced human annotations: independent of this project, NOT expert-verified (protocol.md)",
         "provenance": {"git_commit": commit, "python": platform.python_version(), "numpy": np.__version__, "code_sha256": code,
                        "annotation_files": linfo["files"], "archive_sha256": {f"data/experiment_archives/axis1_real_chord_validation/{k}": v for k, v in arch.items()}},
         "verification": {"source_files_unchanged": before == after, "source_files": len(before), "implementation_checks": checks,
                          "max_A_vs_exp3": max(c["A_vs_exp3_Dchord_Bfb_max_abs_dH"] for c in checks.values()),
                          "max_B0_vs_A": max(c["B0_vs_A_max_abs_weight"] for c in checks.values()),
                          "B0_top_mismatches": sum(c["B0_vs_A_top_mismatch"] for c in checks.values()),
                          "max_B_vs_exp4": max(c["B_vs_exp4_chord_weights_max_abs"] for c in checks.values())},
         "labels": linfo, "settings": {"methods": METHODS, "gammas": GAMMAS, "gamma": G.GAMMA, "kappa": G.KAPPA, "seed": SEED},
         **res, "seconds": time.perf_counter() - t_all}
    (HERE / "results.json").write_text(json.dumps(R, indent=1, default=lambda o: None) + "\n")
    print(f"done in {R['seconds']:.1f}s; sources unchanged: {before == after}")
    return 0


# ------------------------------------------------------------------ analysis


def analyze(seg_rows: List[Dict], note_rows: List[Dict]) -> Dict[str, Any]:
    lab = [r for r in seg_rows if r["label_status"] == "label" and r.get("label_kind") == "chord" and not r.get("label_single_pc")]
    out: Dict[str, Any] = {}
    st_counts: Dict[str, Dict[str, float]] = {}
    for r in seg_rows:
        k = r["label_status"]
        d = st_counts.setdefault(k, {"segments": 0, "seconds": 0.0})
        d["segments"] += 1
        d["seconds"] += r["dur"]
    out["segment_label_status"] = st_counts
    out["labelled"] = {"segments": len(lab), "seconds": float(sum(r["dur"] for r in lab)), "songs": len({r["song"] for r in lab}),
                       "single_pc_segments": sum(1 for r in seg_rows if r["label_status"] == "label" and r.get("label_single_pc")),
                       "N_segments": sum(1 for r in seg_rows if r["label_status"] == "label" and r.get("label_kind") == "N"),
                       "set_in_vocab_segments": sum(1 for r in lab if r["label_set_idx"] >= 0),
                       "quality_in_vocab_segments": sum(1 for r in lab if r["label_quality"]),
                       "oov_segments": sum(1 for r in lab if r["label_set_idx"] < 0),
                       "label_quality_seconds": {}}
    for r in lab:
        q = r["label_quality"] or f"OOV:{r.get('label_oov_name') or 'other'}" + ("(set in vocab)" if r["label_set_idx"] >= 0 else "")
        out["labelled"]["label_quality_seconds"][q] = out["labelled"]["label_quality_seconds"].get(q, 0.0) + r["dur"]

    def metr(rows, m):
        if not rows:
            return None
        w = np.array([r["dur"] for r in rows])
        se = np.array([r["label_set_idx"] >= 0 for r in rows])
        top = np.array([r[f"top_{m}"] for r in rows])
        exact = np.array([t >= 0 and t == r["label_set_idx"] for t, r in zip(top, rows)])
        qn = np.array([bool(r["label_quality"]) for r in rows])
        name = np.array([t >= 0 and (r["label_quality"], r["label_root"]) in [tuple(x) for x in members(t)] for t, r in zip(top, rows)])
        root_any = np.array([t >= 0 and r["label_root"] in {rr for _, rr in members(t)} for t, r in zip(top, rows)])
        root_strict = np.array([t >= 0 and members(t)[0][1] == r["label_root"] for t, r in zip(top, rows)])
        jac = np.array([0.0 if t < 0 else len(VOC.pitch_sets[t] & frozenset(r["label_pcs"])) / len(VOC.pitch_sets[t] | frozenset(r["label_pcs"])) for t, r in zip(top, rows)])
        t3 = np.array([r["label_set_idx"] in r[f"rank_{m}"][:3] for r in rows])
        t5 = np.array([r["label_set_idx"] in r[f"rank_{m}"][:5] for r in rows])
        cov = top >= 0
        wa = lambda x, mk: float(np.sum(w[mk] * x[mk]) / np.sum(w[mk])) if mk.any() else None  # noqa: E731
        ua = lambda x, mk: float(np.mean(x[mk])) if mk.any() else None  # noqa: E731
        allm = np.ones(len(rows), bool)
        return {"segments": len(rows), "seconds": float(w.sum()), "segments_set_eval": int(se.sum()), "coverage": wa(cov.astype(float), allm),
                "exact_set": wa(exact.astype(float), se), "exact_set_unweighted": ua(exact.astype(float), se),
                "exact_set_given_scored": wa(exact.astype(float), se & cov),
                "exact_name": wa(name.astype(float), qn), "exact_name_n": int(qn.sum()),
                "root_any": wa(root_any.astype(float), allm), "root_strict": wa(root_strict.astype(float), allm), "root_any_unweighted": ua(root_any.astype(float), allm),
                "jaccard_mean": wa(jac, allm), "jaccard_ge_0.5": wa((jac >= 0.5).astype(float), allm),
                "top3": wa(t3.astype(float), se), "top5": wa(t5.astype(float), se), "top3_unweighted": ua(t3.astype(float), se)}

    out["methods"] = {m: metr(lab, m) for m in METHODS}
    songs = sorted({r["song"] for r in lab})
    out["per_song"] = {s: {m: metr([r for r in lab if r["song"] == s], m) for m in ("A", "B")} for s in songs}
    for m in ("A", "B"):
        vals = [out["per_song"][s][m]["exact_set"] for s in songs if out["per_song"][s][m]["exact_set"] is not None]
        out["methods"][m]["exact_set_song_mean"] = float(np.mean(vals)) if vals else None
        out["methods"][m]["exact_set_song_bootstrap"] = bootstrap(vals)
    # by label quality
    out["by_label_quality"] = {}
    for q in sorted({r["label_quality"] or "OOV" for r in lab}):
        rows = [r for r in lab if (r["label_quality"] or "OOV") == q]
        out["by_label_quality"][q] = {m: metr(rows, m) for m in ("A", "B")}
    # confusion
    conf = {}
    for m in ("A", "B"):
        c: Dict[str, float] = {}
        per_song: Dict[str, Dict[str, float]] = {}
        for r in lab:
            if r["label_set_idx"] < 0 and r[f"top_{m}"] >= 0:
                cat = "oov_label"
            else:
                cat = confusion(r[f"top_{m}"], {"pcs": frozenset(r["label_pcs"]), "root": r["label_root"], "quality": r["label_quality"]})
            c[cat] = c.get(cat, 0.0) + r["dur"]
            per_song.setdefault(r["song"], {}).setdefault(cat, 0.0)
            per_song[r["song"]][cat] += r["dur"]
        tot = sum(c.values())
        conf[m] = {"share_of_time": {k: v / tot for k, v in sorted(c.items(), key=lambda kv: -kv[1])},
                   "per_song_top_error": {s: max(((k, v / sum(d.values())) for k, v in d.items() if k != "correct"), key=lambda kv: kv[1], default=("none", 0.0)) for s, d in per_song.items()}}
    out["confusion"] = conf
    # quality confusion matrix (label quality -> predicted quality family), method A, seconds
    qm: Dict[str, Dict[str, float]] = {}
    for r in lab:
        lq = r["label_quality"] or "OOV"
        t = r["top_A"]
        pq = "abstain" if t < 0 else "+".join(VOC.qualities[t])
        qm.setdefault(lq, {})
        qm[lq][pq] = qm[lq].get(pq, 0.0) + r["dur"]
    out["quality_confusion_A_seconds"] = qm
    # MIREX-style time-weighted exact-set score over all annotated time, incl. boundaries (approximated by segment-level labels + boundary counted as wrong)
    out["no_chord"] = "not measurable: the Hooktheory source has no explicit no-chord labels (gaps are unannotated)"
    out["confidence"] = confidence(lab)
    out["prior"] = prior_analysis(lab)
    out["compatibility"] = compatibility(note_rows)
    out["examples"] = examples(seg_rows, lab, note_rows)
    return out


def confidence(lab: List[Dict]) -> Dict[str, Any]:
    rows = [r for r in lab if r["label_set_idx"] >= 0]
    y = np.array([r["top_A"] == r["label_set_idx"] for r in rows])
    yj = np.array([r["top_A"] >= 0 and len(VOC.pitch_sets[r["top_A"]] & frozenset(r["label_pcs"])) / len(VOC.pitch_sets[r["top_A"]] | frozenset(r["label_pcs"])) >= 0.5 for r in rows])
    w = np.array([r["dur"] for r in rows])
    feats = {k: np.array([r[k] for r in rows]) for k in ("c_best", "margin", "post_top", "r_best", "Ic")}
    song = np.array([r["song"] for r in rows])
    status = np.array([r["status"] for r in rows])
    out: Dict[str, Any] = {"segments": len(rows), "base_accuracy": float(np.sum(w * y) / w.sum()), "gates": [], "auroc": {}, "reliability_c_best": [], "curve": []}
    for g in GAMMAS:
        acc_m = feats["c_best"] >= g
        out["gates"].append({"gamma": g, "coverage_time": float(w[acc_m].sum() / w.sum()), "acc_accepted": float(np.sum(w[acc_m] * y[acc_m]) / w[acc_m].sum()) if acc_m.any() else None,
                             "acc_rejected": float(np.sum(w[~acc_m] * y[~acc_m]) / w[~acc_m].sum()) if (~acc_m).any() else None,
                             "jaccard_ge_0.5_accepted": float(np.sum(w[acc_m] * yj[acc_m]) / w[acc_m].sum()) if acc_m.any() else None,
                             "jaccard_ge_0.5_rejected": float(np.sum(w[~acc_m] * yj[~acc_m]) / w[~acc_m].sum()) if (~acc_m).any() else None,
                             "n_accepted": int(acc_m.sum()), "n_rejected": int((~acc_m).sum())})
    rng = np.random.default_rng(SEED)
    us = np.unique(song)
    for k, x in feats.items():
        a = auroc(x, y)
        bs = []
        for _ in range(2000):
            pick = rng.choice(us, us.size)
            idx = np.concatenate([np.flatnonzero(song == q) for q in pick])
            v = auroc(x[idx], y[idx])
            if v is not None:
                bs.append(v)
        out["auroc"][k] = {"exact": a, "exact_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None, "jaccard_ge_0.5": auroc(x, yj)}
    edges = (-np.inf, 0.0, 0.05, 0.10, 0.15, 0.20, np.inf)
    for i in range(len(edges) - 1):
        mk = (feats["c_best"] >= edges[i]) & (feats["c_best"] < edges[i + 1])
        out["reliability_c_best"].append({"bin": [edges[i], edges[i + 1]], "n": int(mk.sum()), "seconds": float(w[mk].sum()),
                                          "accuracy": float(np.sum(w[mk] * y[mk]) / w[mk].sum()) if mk.any() else None})
    order = np.argsort(-feats["c_best"])
    cw = np.cumsum(w[order])
    cy = np.cumsum((w * y)[order])
    for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        i = int(np.searchsorted(cw, q * cw[-1]))
        i = min(i, len(cw) - 1)
        out["curve"].append({"coverage": q, "accuracy": float(cy[i] / cw[i]), "c_best_threshold": float(feats["c_best"][order][i])})
    over = feats["post_top"] >= 0.9
    out["overconfidence"] = {"share_time_post_ge_0.9": float(w[over].sum() / w.sum()), "accuracy_post_ge_0.9": float(np.sum(w[over] * y[over]) / w[over].sum()) if over.any() else None,
                             "wrong_with_post_ge_0.9_share_of_errors": float(np.sum(w[over & ~y]) / np.sum(w[~y])) if (~y).any() else None,
                             "by_status": {stt: {"seconds": float(w[status == stt].sum()), "accuracy": float(np.sum(w[status == stt] * y[status == stt]) / w[status == stt].sum()) if (status == stt).any() else None,
                                                 "post_top_median": float(np.median(feats["post_top"][status == stt])) if (status == stt).any() else None}
                                           for stt in ("CHORD", "LOW_EVIDENCE", "INSUFFICIENT")}}
    # leave-one-song-out logistic calibration on [c_best, margin]
    X = np.stack([feats["c_best"], feats["margin"]], 1)
    p_hat = np.full(len(rows), np.nan)
    for q in us:
        tr = song != q
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = np.concatenate([np.ones((tr.sum(), 1)), (X[tr] - mu) / sd], 1)
        beta = np.zeros(3)
        for _ in range(50):
            pr = 1 / (1 + np.exp(-Z @ beta))
            g = Z.T @ ((pr - y[tr]) * w[tr]) + 1e-3 * beta
            Hh = (Z * (pr * (1 - pr) * w[tr])[:, None]).T @ Z + 1e-3 * np.eye(3)
            beta -= np.linalg.solve(Hh, g)
        Zt = np.concatenate([np.ones(((~tr).sum(), 1)), (X[~tr] - mu) / sd], 1)
        p_hat[~tr] = 1 / (1 + np.exp(-Zt @ beta))
    brier = float(np.sum(w * (p_hat - y) ** 2) / w.sum())
    base = float(np.sum(w * (out["base_accuracy"] - y) ** 2) / w.sum())
    rel = []
    for lo_, hi_ in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
        mk = (p_hat >= lo_) & (p_hat < hi_)
        rel.append({"bin": [lo_, hi_], "n": int(mk.sum()), "mean_pred": float(np.average(p_hat[mk], weights=w[mk])) if mk.any() else None,
                    "observed": float(np.sum(w[mk] * y[mk]) / w[mk].sum()) if mk.any() else None})
    out["loso_calibration"] = {"features": ["c_best", "margin"], "brier": brier, "brier_constant_base_rate": base, "reliability": rel,
                               "note": "calibrated on these development annotations (leave-one-song-out); not independently validated"}
    return out


def prior_analysis(lab: List[Dict]) -> Dict[str, Any]:
    rows = [r for r in lab if r["label_set_idx"] >= 0]
    w = np.array([r["dur"] for r in rows])
    yA = np.array([r["top_A"] == r["label_set_idx"] for r in rows])
    song = np.array([r["song"] for r in rows])
    out: Dict[str, Any] = {"segments": len(rows), "by_beta": {}, "splits": {}}
    margin = np.array([r["margin"] for r in rows])
    mb = np.clip(np.searchsorted(MARGIN_EDGES, margin, side="right") - 1, 0, 3)
    split_defs = {"status:CHORD": np.array([r["status"] == "CHORD" for r in rows]), "status:LOW_EVIDENCE": np.array([r["status"] == "LOW_EVIDENCE" for r in rows]),
                  **{f"margin:[{MARGIN_EDGES[i]:g},{MARGIN_EDGES[i + 1]:g})": mb == i for i in range(4)},
                  "recurring": np.array([r.get("recurrence") == "recurring" for r in rows]), "intermediate": np.array([r.get("recurrence") == "intermediate" for r in rows]),
                  "one_off": np.array([r.get("recurrence") == "one_off" for r in rows]),
                  "diatonic": np.array([r.get("diatonic") is True for r in rows]), "borrowed_non_diatonic": np.array([r.get("diatonic") is False for r in rows]),
                  "near_key_change": np.array([bool(r.get("near_key_change")) for r in rows])}
    for m in ("B", "rep_b0.01", "rep_b0.02", "rep_b0.08", "vocab_b0.04", "section_b0.04", "key_b0.01", "B0"):
        yB = np.array([r[f"top_{m}"] == r["label_set_idx"] for r in rows])
        ch = np.array([r[f"top_{m}"] != r["top_A"] for r in rows])
        fix, harm = ~yA & yB, yA & ~yB
        per = [float(np.sum(w[song == s] * (yB[song == s].astype(float) - yA[song == s])) / w[song == s].sum()) for s in np.unique(song)]
        d = {"changed_segments": int(ch.sum()), "changed_share_time": float(w[ch].sum() / w.sum()), "fixes": int(fix.sum()), "harms": int(harm.sum()),
             "changed_neither_right": int((ch & ~yA & ~yB).sum()), "fix_seconds": float(w[fix].sum()), "harm_seconds": float(w[harm].sum()),
             "net_accuracy_time": float((np.sum(w * yB) - np.sum(w * yA)) / w.sum()), "net_song_bootstrap": bootstrap(per)}
        out["by_beta"][m] = d
    yB = np.array([r["top_B"] == r["label_set_idx"] for r in rows])
    ch = np.array([r["top_B"] != r["top_A"] for r in rows])
    for k, mk in split_defs.items():
        if not mk.any():
            out["splits"][k] = {"segments": 0}
            continue
        out["splits"][k] = {"segments": int(mk.sum()), "seconds": float(w[mk].sum()), "acc_A": float(np.sum(w[mk] * yA[mk]) / w[mk].sum()),
                            "acc_B": float(np.sum(w[mk] * yB[mk]) / w[mk].sum()), "changed": int((ch & mk).sum()), "fixes": int((~yA & yB & mk).sum()),
                            "harms": int((yA & ~yB & mk).sum())}
    return out


def compatibility(note_rows: List[Dict]) -> Dict[str, Any]:
    rows = [r for r in note_rows if r.get("H_A_sung") is not None]
    out: Dict[str, Any] = {"notes": len(rows), "notes_set_only_reference": sum(r["ref_kind"] == "set_only" for r in rows),
                           "seconds": float(sum(r["dur"] for r in rows))}
    if not rows:
        return out
    ref = np.array([r["H_ref_sung"] for r in rows])
    w = np.array([r["dur"] for r in rows])
    tiers = [r["ref_tier_sung"] for r in rows if r["ref_tier_sung"] is not None]
    out["sung_note_reference_tier_share"] = {["T1 chord tone", "T2 extension", "T3 tension", "T4 clash"][t]: tiers.count(t) / len(tiers) for t in range(4)} if tiers else None
    for m in ("A", "B"):
        hp = np.array([r[f"H_{m}_sung"] if r.get(f"H_{m}_sung") is not None else np.nan for r in rows])
        ok = ~np.isnan(hp)
        d = np.abs(hp[ok] - ref[ok])
        wrong = np.array([r.get(f"chord_wrong_{m}", False) for r in rows])[ok]
        out[m] = {"notes": int(ok.sum()), "mean_abs_dH_sung": float(np.average(d, weights=w[ok])), "share_ge_1/3": float(np.average(d >= 1 / 3 - 1e-9, weights=w[ok])),
                  "share_ge_2/3": float(np.average(d >= 2 / 3 - 1e-9, weights=w[ok])),
                  "mean_abs_dH_12pcs": float(np.average(np.array([r[f"H_{m}_mae12"] for r in rows])[ok], weights=w[ok])),
                  "corr_sung": float(np.corrcoef(hp[ok], ref[ok])[0, 1]),
                  "crosstab_time_share": {"chord_right_score_close": float(np.average((~wrong) & (d < 0.1), weights=w[ok])),
                                          "chord_right_score_off": float(np.average((~wrong) & (d >= 0.1), weights=w[ok])),
                                          "chord_wrong_score_close(<0.1)": float(np.average(wrong & (d < 0.1), weights=w[ok])),
                                          "chord_wrong_score_off(>=0.1)": float(np.average(wrong & (d >= 0.1) & (d < 1 / 3), weights=w[ok])),
                                          "chord_wrong_score_material(>=1/3)": float(np.average(wrong & (d >= 1 / 3 - 1e-9), weights=w[ok]))},
                  "mean_H_pred": float(np.average(hp[ok], weights=w[ok])), "mean_H_ref": float(np.average(ref[ok], weights=w[ok]))}
    pr = np.array([r["prod"] for r in rows])
    dp = np.abs(pr - ref)
    out["production"] = {"mean_abs_dH_sung": float(np.average(dp, weights=w)), "share_ge_1/3": float(np.average(dp >= 1 / 3 - 1e-9, weights=w)),
                         "corr_sung": float(np.corrcoef(pr, ref)[0, 1]), "mean_prod": float(np.average(pr, weights=w))}
    return out


def examples(seg_rows, lab, note_rows) -> Dict[str, List[Dict]]:
    def seg_ex(r, extra=None):
        d = {"song": r["song"], "t": f"{r['t0']:.2f}-{r['t1']:.2f}", "label": r["label"], "label_raw": r["label_raw"], "key": r.get("key"),
             "A": set_name(r["top_A"]), "B": set_name(r["top_B"]), "top5_A": [set_name(q) for q in r["rank_A"]], "status": r["status"],
             "c_best": round(r["c_best"], 3), "margin": round(r["margin"], 4), "post_top": round(r["post_top"], 3), "chroma_top5": r["seg_chroma_top"]}
        if extra:
            d.update(extra)
        return d

    se = [r for r in lab if r["label_set_idx"] >= 0]
    ok = lambda r, m="A": r[f"top_{m}"] == r["label_set_idx"]  # noqa: E731

    def pick(cands, key, k=6):
        seen, out = {}, []
        for r in sorted(cands, key=key):
            if seen.get(r["song"], 0) >= 2:
                continue
            seen[r["song"]] = seen.get(r["song"], 0) + 1
            out.append(seg_ex(r))
            if len(out) == k:
                break
        return out

    ex = {"correct_clear": pick([r for r in se if ok(r) and r["status"] == "CHORD"], lambda r: -r["c_best"]),
          "wrong_clear_confident": pick([r for r in se if not ok(r) and r["status"] == "CHORD"], lambda r: -r["c_best"]),
          "ambiguous_voicing_in_top3": pick([r for r in se if not ok(r) and r["label_set_idx"] in r["rank_A"][:3]], lambda r: r["margin"]),
          "prior_fixes": pick([r for r in se if not ok(r) and ok(r, "B")], lambda r: -r["dur"], 10),
          "prior_harms": pick([r for r in se if ok(r) and not ok(r, "B")], lambda r: -r["dur"], 10),
          "posterior_ge_0.9_wrong": pick([r for r in se if not ok(r) and r["post_top"] >= 0.9], lambda r: -r["post_top"]),
          "low_evidence_correct": pick([r for r in se if ok(r) and r["status"] == "LOW_EVIDENCE"], lambda r: r["c_best"]),
          "oov_labels": pick([r for r in lab if r["label_set_idx"] < 0], lambda r: -r["dur"])}
    nr = [r for r in note_rows if r.get("H_A_sung") is not None]
    long_multi = sorted([r for r in nr if r["n_label_sets"] >= 2], key=lambda r: -r["dur"])[:8]
    big = sorted(nr, key=lambda r: -abs(r["H_A_sung"] - r["H_ref_sung"]))[:10]
    same = [r for r in nr if r.get("chord_wrong_A") and abs(r["H_A_sung"] - r["H_ref_sung"]) < 0.05]
    same = sorted(same, key=lambda r: -r["dur"])[:8]

    def note_ex(r):
        sr = next(x for x in seg_rows if x["song"] == r["song"] and x["seg"] == r["dominant_seg"])
        return {"song": r["song"], "t": f"{r['start']:.2f}-{r['end']:.2f}", "dur": round(r["dur"], 2), "sung_pc": M.PC_NAMES[r["pc"]], "label(dominant)": sr.get("label"),
                "A(dominant)": set_name(sr["top_A"]), "B(dominant)": set_name(sr["top_B"]), "H_ref": round(r["H_ref_sung"], 3), "H_A": round(r["H_A_sung"], 3),
                "H_B": None if r.get("H_B_sung") is None else round(r["H_B_sung"], 3), "prod": round(r["prod"], 3), "label_sets_in_note": r["n_label_sets"]}
    ex["long_notes_across_chord_changes"] = [note_ex(r) for r in long_multi]
    ex["notes_largest_score_change_from_misidentification"] = [note_ex(r) for r in big]
    ex["wrong_chord_same_score"] = [note_ex(r) for r in same]
    return ex


if __name__ == "__main__":
    raise SystemExit(main())
