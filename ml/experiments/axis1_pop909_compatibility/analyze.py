"""
Axis 1 Experiment 7 — POP909-CL melody/chord patterns and rule evaluation (protocol.md).

Usage, from the repo root:
    venv/bin/python -I ml/experiments/axis1_pop909_compatibility/analyze.py
"""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXP = HERE.parent
for p in (HERE, EXP / "axis1_compatibility_logic", EXP / "axis1_chord_compatibility", EXP / "axis1_hybrid_chroma_chords", EXP / "axis1_global_context", REPO / "backend"):
    sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

import pop909_extract as X  # noqa: E402
import rules as RU  # noqa: E402
import compat_rules as CR  # noqa: E402
import chord_model as M  # noqa: E402
import scenarios as SC  # noqa: E402
import melodic_context as MC  # noqa: E402
import hybrid_model as HM  # noqa: E402
import global_context_model as G  # noqa: E402
import axis1_chord_compatibility as X2  # noqa: E402

ARCH = REPO / "data" / "experiment_archives" / "axis1_pop909_compatibility"
TN = CR.TNAME
TEMPI = (70, 100, 130)
THETAS = (0.25, 0.5, 0.75, 1.0)
VALID_NCT = (1, 2, 3, 4, 5, 6, 7)         # PT NT SUS RET ANT APP ESC (RU.TB_CODES indices)
SEED = 20261128


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ================================================================ build the note table


def build() -> Dict[str, Any]:
    sp = X.split()
    group = {p: "dev" for p in sp["dev"]} | {p: "holdout" for p in sp["holdout"]}
    cols: Dict[str, List] = defaultdict(list)
    audit = Counter()
    oov = Counter()
    chord_q = Counter()
    verify = {"pieces": 0, "notes": 0, "context_mismatch": 0, "textbook_mismatch": 0}
    offset = 0
    for pid in sorted(group):
        P = X.load_piece(pid)
        T = X.piece_table(P)
        B = X.blocks_arrays(P)
        n = len(T["midi"])
        audit["pieces"] += 1
        audit["melody_raw"] += P["n_raw_melody"]
        audit["melody_simultaneous_dropped"] += P["n_simul"]
        audit["melody_truncated"] += P["n_trunc"]
        audit["chord_blocks"] += len(P["blocks"])
        for b in P["blocks"]:
            if b["q"]:
                chord_q[b["q"]] += 1
            else:
                oov[b["oov"].split(":")[0] if b["oov"].startswith("other") else b["oov"]] += 1
            audit["root_ambiguous_blocks"] += bool(b["root_ambiguous"])
        if verify["pieces"] < 25 and all(b["q"] for b in P["blocks"]) and group[pid] == "dev":
            v = RU.verify_against_exp6(T, B, CR.B_IDX)
            verify["pieces"] += 1
            for k in ("notes", "context_mismatch", "textbook_mismatch"):
                verify[k] += v[k]
        TVA, TVB = RU.tier_vectors(B, CR.A_IDX), RU.tier_vectors(B, CR.B_IDX)
        HA = RU.window_H(B, TVA, T["on"], T["off"])
        HB = RU.window_H(B, TVB, T["on"], T["off"])
        Haf = {t: RU.window_H(B, TVB, T["off"], T["off"] + 0.5 * t / 60.0) for t in TEMPI}
        tb = RU.textbook(T)
        cols["pid"] += [pid] * n
        cols["group"] += [group[pid]] * n
        for k in ("on", "off", "dur", "ioi", "midi", "covered", "crosses", "dist_change", "downbeat", "strong", "on_beat", "key_tonic", "key_mode",
                  "dom_root", "mid_root", "dom_vidx", "dom_ambig", "dom_share"):
            cols[k].append(T[k])
        cols["dom_q"].append(np.array([q or "" for q in T["dom_q"]]))
        cols["dom_oov"].append(np.array([o or "" for o in T["dom_oov"]]))
        cols["mid_q"].append(np.array([q or "" for q in T["mid_q"]]))
        cols["prev"].append(np.where(T["prev"] >= 0, T["prev"] + offset, -1))
        cols["next"].append(np.where(T["next"] >= 0, T["next"] + offset, -1))
        cols["mid_pcs"].append(T["mid_pcs"])
        cols["mid_block"].append(T["mid_block"])
        cols["HA"].append(HA)
        cols["HB"].append(HB)
        for t in TEMPI:
            cols[f"Haf{t}"].append(Haf[t])
        cols["tb"].append(tb.astype(np.int8))
        offset += n
    out = {}
    for k, v in cols.items():
        out[k] = np.array(v) if isinstance(v[0], str) else np.concatenate(v)
    out["pc"] = out["midi"] % 12
    out["iv"] = np.where(out["dom_root"] >= 0, (out["pc"] - out["dom_root"]) % 12, -1)
    return {"T": out, "audit": dict(audit), "oov_blocks": dict(oov.most_common()), "chord_quality_blocks": dict(chord_q.most_common()), "verify": verify}


# ================================================================ helpers


def song_bootstrap(vals_by_song: Dict[str, float], n=5000):
    x = np.array([v for v in vals_by_song.values() if np.isfinite(v)])
    if not x.size:
        return [None, None, None]
    rng = np.random.default_rng(SEED)
    b = x[rng.integers(0, x.size, (n, x.size))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def tier_of(idx, q, iv):
    return int(idx[q][iv])


def degree_label(root, tonic, mode):
    d = (root - tonic) % 12
    return (X.MINOR_DEG if mode else X.MAJOR_DEG).get(d, "chromatic")


# ================================================================ pattern analyses


def cell_profiles(T, mask) -> Dict[str, Any]:
    """Per (quality, interval): usage, behaviour profile, structural indices."""
    ok = mask & (T["dom_q"] != "") & (T["covered"] >= 0.5) & (T["tb"][np.arange(len(T["pc"])), T["pc"]] >= 0)
    sung_tb = T["tb"][np.arange(len(T["pc"])), T["pc"]]
    # key-only expectation of scale degrees, from the same subset
    deg = (T["pc"] - T["key_tonic"]) % 12
    kp = {mo: np.bincount(deg[ok & (T["key_mode"] == mo)], weights=T["dur"][ok & (T["key_mode"] == mo)], minlength=12) for mo in (0, 1)}
    kp = {mo: v / v.sum() for mo, v in kp.items()}
    out = {}
    for q in CR.QUALS:
        mq = ok & (T["dom_q"] == q)
        if not mq.any():
            continue
        ctm = mq & (T["iv"] >= 0) & np.isin(T["iv"], list(M.QUALITIES[q]))
        ct_long = float(np.mean(T["dur"][ctm] >= 1.0)) if ctm.any() else np.nan
        # expected interval distribution given key alone
        exp_iv = np.zeros(12)
        for mo in (0, 1):
            mm = mq & (T["key_mode"] == mo)
            if not mm.any():
                continue
            rel = (T["dom_root"][mm] - T["key_tonic"][mm]) % 12
            w = T["dur"][mm]
            for iv in range(12):
                exp_iv[iv] += np.sum(w * kp[mo][(rel + iv) % 12])
        exp_iv /= exp_iv.sum()
        tot = T["dur"][mq].sum()
        for iv in range(12):
            mc = mq & (T["iv"] == iv)
            nn = int(mc.sum())
            if not nn:
                continue
            tbc = sung_tb[mc]
            expl = np.isin(tbc, VALID_NCT)
            unex = tbc == 8
            long_ = T["dur"][mc] >= 1.0
            share = float(T["dur"][mc].sum() / tot)
            d = {"quality": q, "interval": iv, "name": CR.IV_NAME[iv], "A": TN[tier_of(CR.A_IDX, q, iv)], "B": TN[tier_of(CR.B_IDX, q, iv)],
                 "cst": f"{TN[CR.BAND[q][1][iv]]}..{TN[CR.BAND[q][0][iv]]}", "n": nn, "pieces": int(len(set(T["pid"][mc]))), "time_share_in_quality": share,
                 "key_lift": share / exp_iv[iv] if exp_iv[iv] > 0 else None, "dur_median": float(np.median(T["dur"][mc])), "share_dur_ge_1": float(long_.mean()),
                 "share_downbeat": float(T["downbeat"][mc].mean()), "share_strong": float(T["strong"][mc].mean()),
                 "chord_tone": iv in M.QUALITIES[q]}
            if iv not in M.QUALITIES[q]:
                d.update({"explained_share": float(expl.mean()), "unexplained_share": float(unex.mean()),
                          "tb_classes": {RU.TB_CODES[c]: int(np.sum(tbc == c)) for c in range(9) if np.sum(tbc == c)},
                          "SR": float(np.mean(long_ & unex) / ct_long) if ct_long > 0 else None,
                          "exposure": float(np.mean(T["strong"][mc] & unex))})
                # per-piece SR for majority test
                per = {}
                for pid in set(T["pid"][mc]):
                    pm = mc & (T["pid"] == pid)
                    if pm.sum() >= 5:
                        per[pid] = float(np.mean((T["dur"][pm] >= 1.0) & (sung_tb[pm] == 8)) / ct_long) if ct_long > 0 else np.nan
                d["per_piece_SR"] = per
            out[f"{q}|{iv}"] = d
        out[f"{q}|CT_long_share"] = ct_long
    return out


def function_split(T, mask, cells) -> Dict[str, Any]:
    ok = mask & (T["dom_q"] != "") & (T["covered"] >= 0.5)
    sung_tb = T["tb"][np.arange(len(T["pc"])), T["pc"]]
    deg = np.array([degree_label(r, t, mo) if r >= 0 else "" for r, t, mo in zip(T["dom_root"], T["key_tonic"], T["key_mode"])])
    out = {}
    for q, iv in cells:
        mq = ok & (T["dom_q"] == q)
        ctm = mq & np.isin(T["iv"], list(M.QUALITIES[q]))
        rows = {}
        for dg in sorted(set(deg[mq])):
            md = mq & (deg == dg)
            mc = md & (T["iv"] == iv)
            ct_long = float(np.mean(T["dur"][ctm & (deg == dg)] >= 1.0)) if (ctm & (deg == dg)).any() else np.nan
            if mc.sum() < 20:
                continue
            tbc = sung_tb[mc]
            k = np.flatnonzero(mc)[0]
            dkey = TN[CR.D_key_tier(q, int(T["dom_root"][k]), iv, (int(T["key_tonic"][k]), "minor" if T["key_mode"][k] else "major"))]
            rows[f"{'minor' if (T['key_mode'][mc] == 1).mean() > 0.5 else 'major'}:{dg}"] = {
                "n": int(mc.sum()), "pieces": int(len(set(T["pid"][mc]))), "time_share_in_function": float(T["dur"][mc].sum() / T["dur"][md].sum()),
                "explained_share": float(np.isin(tbc, VALID_NCT).mean()), "SR": float(np.mean((T["dur"][mc] >= 1) & (tbc == 8)) / ct_long) if ct_long > 0 else None,
                "share_dur_ge_1": float(np.mean(T["dur"][mc] >= 1)), "D_key_tier": dkey}
        out[f"{q}|{iv} ({CR.IV_NAME[iv]})"] = {"B": TN[tier_of(CR.B_IDX, q, iv)], "band": f"{TN[CR.BAND[q][1][iv]]}..{TN[CR.BAND[q][0][iv]]}", "by_function": rows}
    return out


def movement(T, mask) -> Dict[str, Any]:
    ok = mask & (T["dom_q"] != "") & (T["covered"] >= 0.5)
    sung_tb = T["tb"][np.arange(len(T["pc"])), T["pc"]]
    nct = ok & (sung_tb >= 1)
    Bt = np.array([tier_of(CR.B_IDX, q, iv) if q else -1 for q, iv in zip(T["dom_q"], T["iv"])])
    out = {"melody_notes": int(ok.sum()), "chord_tone_share": float(np.mean(sung_tb[ok] == 0)),
           "nct_class_share": {RU.TB_CODES[c]: float(np.mean(sung_tb[nct] == c)) for c in range(1, 9)}, "by_B_tier": {}}
    for t in range(1, 4):
        mk = nct & (Bt == t)
        if mk.any():
            out["by_B_tier"][TN[t]] = {"n": int(mk.sum()), **{RU.TB_CODES[c]: float(np.mean(sung_tb[mk] == c)) for c in range(1, 9)}}
    # resolution: next note a chord tone by step
    hn = T["next"] >= 0
    nx = np.where(hn, T["next"], 0)
    res = hn & (np.abs(T["midi"][nx] - T["midi"]) <= 2) & (np.abs(T["midi"][nx] - T["midi"]) >= 1) & (sung_tb[nx] == 0)
    for t in range(0, 4):
        mk = ok & (Bt == t)
        if mk.any():
            out.setdefault("next_is_stepwise_chord_tone", {})[TN[t]] = float(res[mk].mean())
    return out


def durations(T, mask) -> Dict[str, Any]:
    ok = mask & (T["dom_q"] != "") & (T["covered"] >= 0.5)
    sung_tb = T["tb"][np.arange(len(T["pc"])), T["pc"]]
    Bt = np.array([tier_of(CR.B_IDX, q, iv) if q else -1 for q, iv in zip(T["dom_q"], T["iv"])])
    q = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in (10, 25, 50, 75, 90)} if x.size else None  # noqa: E731
    out = {"by_B_tier": {TN[t]: {"n": int((ok & (Bt == t)).sum()), **(q(T["dur"][ok & (Bt == t)]) or {}), "share_ge_1": float(np.mean(T["dur"][ok & (Bt == t)] >= 1))} for t in range(4)},
           "by_textbook": {RU.TB_CODES[c]: {"n": int((ok & (sung_tb == c)).sum()), **(q(T["dur"][ok & (sung_tb == c)]) or {})} for c in range(9)}}
    pn = ok & np.isin(sung_tb, (1, 2))
    out["PT_NT_share_within"] = {**{f"0.35s@{t}BPM ({0.35 * t / 60:.3f} beats)": float(np.mean(T["dur"][pn] <= 0.35 * t / 60 + 1e-9)) for t in TEMPI},
                                 **{f"{th} beats": float(np.mean(T["dur"][pn] <= th + 1e-9)) for th in THETAS}}
    return out


# ================================================================ rule evaluation


def static_eval(T, mask, cell_sr) -> Dict[str, Any]:
    n = len(T["pc"])
    ok = mask & (T["dom_q"] != "") & (T["covered"] >= 0.5) & ~np.isnan(T["HB"][:, 0])
    idx = np.arange(n)
    sung_tb = T["tb"][idx, T["pc"]]
    expl = ok & np.isin(sung_tb, VALID_NCT)
    sus_un = ok & (sung_tb == 8) & (T["dur"] >= 1)
    alt = np.ones((n, 12), bool)
    alt[idx, T["pc"]] = False
    alt_un = alt & ok[:, None] & (T["tb"] == 8)
    CTO = T["mid_pcs"].astype(float)
    res = {}
    for name, H in (("CTO", CTO), ("A", T["HA"]), ("B", T["HB"])):
        Hs = H[idx, T["pc"]]
        d = {"explained_NCT_static_ge_2/3": float(np.mean(Hs[expl] >= 2 / 3 - 1e-9)),
             "sustained_unexplained_NCT_tiers": {TN[t]: float(np.mean(np.abs(Hs[sus_un] - CR.TV[t]) < 1e-6)) for t in range(4)} if name != "CTO" else None,
             "unexplained_alternatives_ge_2/3": float(np.mean(H[alt_un] >= 2 / 3 - 1e-9)),
             "breadth_pcs_ge_2/3": float(np.mean(np.sum(H[ok] >= 2 / 3 - 1e-9, 1)))}
        res[name] = d
    # rank consistency: tier vs SR across cells (n >= 50)
    cells = [c for c in cell_sr.values() if isinstance(c, dict) and not c["chord_tone"] and c["n"] >= 50 and c.get("SR") is not None]
    sr = np.array([c["SR"] for c in cells])

    def spearman(a, b):
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        return float(np.corrcoef(ra, rb)[0, 1])
    for name, idxt in (("A", CR.A_IDX), ("B", CR.B_IDX)):
        tv = np.array([CR.TV[idxt[c["quality"]][c["interval"]]] for c in cells])
        res[name]["spearman_tier_vs_SR"] = spearman(tv, sr)
    res["cells_used_for_spearman"] = len(cells)
    return res


def context_eval(T, mask, variants: Dict[str, Dict]) -> Dict[str, Any]:
    n = len(T["pc"])
    idx = np.arange(n)
    ok = mask & (T["dom_q"] != "") & (T["covered"] >= 0.5) & ~np.isnan(T["HB"][:, 0])
    cand = (np.nan_to_num(T["HB"], nan=1.0) < M.CTX["candidate_below"]) & ok[:, None]
    sung = np.zeros((n, 12), bool)
    sung[idx, T["pc"]] = True
    valid = np.isin(T["tb"], VALID_NCT)
    unex = T["tb"] == 8
    out = {}
    TT = {k: T[k] for k in ("midi", "prev", "next", "dur")}
    for name, cfg in variants.items():
        Haf = T[f"Haf{cfg.get('tempo', 100)}"]
        code = RU.context(TT, T["HB"], Haf, beat_s=60.0 / cfg.get("tempo", 100), pn_limit_beats=cfg.get("theta"),
                          include_esc=cfg.get("esc", False), esc_limit_beats=cfg.get("esc_theta"))
        lift = (code > 0) & cand
        d = {"recall_sung_explained_NCT": float(np.mean(lift[cand & sung & valid])), "lift_sung_unexplained": float(np.mean(lift[cand & sung & unex])),
             "forgiveness_unexplained_alternatives": float(np.mean(lift[cand & ~sung & unex])),
             "precision_vs_textbook": float(np.mean(valid[lift])) if lift.any() else None,
             "lift_sung": float(np.mean(lift[cand & sung])), "lift_alt": float(np.mean(lift[cand & ~sung]))}
        d["sung_alt_ratio"] = d["lift_sung"] / max(d["lift_alt"], 1e-9)
        d["by_rule"] = {}
        for c, nm in ((1, "PASSING"), (2, "NEIGHBOR"), (3, "SUSPENSION"), (5, "ANTICIPATION"), (6, "ESCAPE")):
            f = (code == c) & cand
            if f.any():
                d["by_rule"][nm] = {"fired": int(f.sum()), "precision": float(np.mean(valid[f])), "fp_rate_unexplained_alt": float(np.mean(f[cand & ~sung & unex])),
                                    "sung_alt_ratio": float(np.mean(f[cand & sung])) / max(float(np.mean(f[cand & ~sung])), 1e-9)}
        # song-level recall (for holdout replication)
        per = {}
        for pid in np.unique(T["pid"][mask]):
            pm = (T["pid"] == pid)[:, None] & cand & sung & valid
            if pm.sum() >= 5:
                per[pid] = float(np.mean(lift[pm]))
        d["song_recall_bootstrap"] = song_bootstrap(per)
        d["_per_song_recall"] = per
        out[name] = d
    return out


def bands_eval(T, mask, fsplit) -> Dict[str, Any]:
    out = {}
    for cell, d in fsplit.items():
        srs = [r["SR"] for r in d["by_function"].values() if r["SR"] is not None and r["n"] >= 30]
        lo, hi = d["band"].split("..")
        out[cell] = {"band": d["band"], "band_width_tiers": TN.index(lo) - TN.index(hi), "SR_range_across_functions": [min(srs), max(srs)] if srs else None,
                     "n_functions": len(srs)}
    return out


# ================================================================ candidate selection


def select_tier_changes(dev_cells, hold_cells) -> Dict[str, Any]:
    def med(cells, tier):
        v = [c["SR"] for c in cells.values() if isinstance(c, dict) and not c["chord_tone"] and c["n"] >= 50 and c.get("SR") is not None and c["B"] == tier]
        return float(np.median(v)) if v else None
    meds = {t: med(dev_cells, t) for t in ("T2", "T3", "T4")}
    meds_h = {t: med(hold_cells, t) for t in ("T2", "T3", "T4")}
    tested = []
    for key, c in dev_cells.items():
        if not isinstance(c, dict) or c["chord_tone"] or c["n"] < 50 or c["pieces"] < 10 or c.get("SR") is None:
            continue
        b = TN.index(c["B"])
        for target in (b - 1, b + 1):
            if target < 1 or target > 3:
                continue
            tt = TN[target]
            promote = target < b
            thr = meds[tt]
            if thr is None:
                continue
            cond_i = c["SR"] >= thr if promote else c["SR"] <= thr
            if not cond_i:
                continue
            h = hold_cells.get(key)
            cond_ii = h is not None and h.get("SR") is not None and meds_h[tt] is not None and (h["SR"] >= meds_h[tt] if promote else h["SR"] <= meds_h[tt])
            lo, hi = c["cst"].split("..")
            cond_iii = TN.index(hi) <= target <= TN.index(lo)
            per = [v for v in c["per_piece_SR"].values() if np.isfinite(v)]
            cond_iv = bool(per) and np.mean([(v >= thr) if promote else (v <= thr) for v in per]) > 0.5
            tested.append({"cell": key, "name": c["name"], "from": c["B"], "to": tt, "dev_SR": c["SR"], "dev_threshold": thr, "holdout_SR": None if h is None else h.get("SR"),
                           "holdout_threshold": meds_h[tt], "i_dev": bool(cond_i), "ii_holdout": bool(cond_ii), "iii_cst": bool(cond_iii),
                           "iv_majority_pieces": bool(cond_iv), "pieces_with_5plus": len(per), "n_dev": c["n"]})
    return {"tier_medians_dev": meds, "tier_medians_holdout": meds_h, "tested": tested,
            "passing_i_to_iv": [t for t in tested if t["i_dev"] and t["ii_holdout"] and t["iii_cst"] and t["iv_majority_pieces"]]}


def scenario_check(new_idx) -> Dict[str, Any]:
    res = {"new_failures": [], "fixed": []}
    for s in SC.scenarios():
        if s["ambiguous"]:
            continue
        iv = (s["sung"] - s["root"]) % 12
        b, nw = TN[int(CR.B_IDX[s["quality"]][iv])], TN[int(new_idx[s["quality"]][iv])]
        acc = set(s["acceptable"])
        if b in acc and nw not in acc:
            res["new_failures"].append(s["id"])
        if b not in acc and nw in acc:
            res["fixed"].append(s["id"])
    br = []
    for bb in SC.breadth():
        v = CR.tier_vec(new_idx, bb["quality"], bb["root"])
        k = int(np.sum(v >= 2 / 3 - 1e-9))
        br.append({"id": bb["id"], "count": k, "ok": bb["min"] <= k <= bb["max"]})
    res["breadth"] = br
    return res


# ================================================================ synthetic phrases (experiment 6 generator)


def synthetic(variants) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED)
    rows = defaultdict(list)
    for _ in range(300):
        P = MC.make_phrase(rng)
        beat = P["beat"]
        notes = P["notes"]
        st = np.array([x[0] for x in notes]) / beat
        en = np.array([x[1] for x in notes]) / beat
        mi = np.array([x[2] for x in notes])
        blocks = {"start": np.array([c[0] for c in P["chords"]]) / beat, "end": np.array([c[1] for c in P["chords"]]) / beat,
                  "q": np.array([c[3] for c in P["chords"]]), "root": np.array([c[2] for c in P["chords"]])}
        mid = 0.5 * (st + en)
        mb = np.clip(np.searchsorted(blocks["start"], mid, side="right") - 1, 0, len(blocks["start"]) - 1)
        pcs = np.array([[p in {(blocks["root"][j] + i) % 12 for i in M.QUALITIES[blocks["q"][j]]} for p in range(12)] for j in mb])
        n = len(mi)
        prev = np.array([i - 1 if i > 0 and st[i] - en[i - 1] <= 0.30 / beat + 1e-9 else -1 for i in range(n)])
        nxt = np.array([i + 1 if i + 1 < n and st[i + 1] - en[i] <= 0.30 / beat + 1e-9 else -1 for i in range(n)])
        T = {"midi": mi, "prev": prev, "next": nxt, "dur": en - st, "mid_pcs": pcs, "mid_block": mb}
        TV = RU.tier_vectors(blocks, CR.B_IDX)
        Hin = RU.window_H(blocks, TV, st, en)
        Haf = RU.window_H(blocks, TV, en, en + 0.5 / beat)
        tb = RU.textbook(T)
        cand = np.nan_to_num(Hin, nan=1.0) < M.CTX["candidate_below"]
        rows["tb"].append(tb[cand])
        for name, cfg in variants.items():
            code = RU.context(T, Hin, Haf, beat_s=beat, pn_limit_beats=cfg.get("theta"), include_esc=cfg.get("esc", False), esc_limit_beats=cfg.get("esc_theta"))
            rows[name].append(code[cand])
    tb = np.concatenate(rows["tb"])
    out = {}
    for name in variants:
        c = np.concatenate(rows[name])
        f = c > 0
        out[name] = {"fired": int(f.sum()), "precision_vs_textbook": float(np.mean(np.isin(tb[f], VALID_NCT))) if f.any() else None,
                     "fp_rate_on_unexplained": float(np.mean(f[tb == 8])), "recall_on_valid": float(np.mean(f[np.isin(tb, VALID_NCT)]))}
    return out


# ================================================================ 63 songs (predicted chords)


def audio_63(variants) -> Dict[str, Any]:
    sel = json.loads((REPO / "data" / "dataset_selections.json").read_text())["songs"]
    TB = CR.vocab_matrices(G.VOCAB, CR.B_IDX)
    acc = {k: {"sung": [], "alt": []} for k in variants}
    by_dur = {k: defaultdict(list) for k in variants}
    for s in sorted(sel):
        h, n = X2.load_song(s)
        t = h["chroma_frame_times_s"].astype(float)
        edges = M.beat_segments(t, h["beat_times_s"].astype(float))
        v = M.segment_mean_chroma(h["other_chroma_cens"].astype(float), t, edges)
        L = G.local_state(v)
        W0 = G.chord_weights(L)
        st, en = n["start_time_s"].astype(float), n["end_time_s"].astype(float)
        mi = n["target_midi_note"].astype(int)
        nn = len(mi)
        seg = np.nan_to_num(W0) @ TB
        seg[np.isnan(W0[:, 0])] = np.nan
        coo = HM.note_weights(edges, st, en)
        HB = HM.aggregate(seg, coo, nn)
        dom = HM.dominant_segment(coo, nn)
        seg_dur = np.diff(edges)
        beat_s = seg_dur[np.clip(dom, 0, len(seg_dur) - 1)]                 # local beat length (s)
        prev = np.array([i - 1 if i > 0 and st[i] - en[i - 1] <= 0.30 + 1e-9 else -1 for i in range(nn)])
        nxt = np.array([i + 1 if i + 1 < nn and st[i + 1] - en[i] <= 0.30 + 1e-9 else -1 for i in range(nn)])
        ok = ~np.isnan(HB[:, 0])
        Haf = np.nan_to_num(HM.aggregate(seg, HM.note_weights(edges, en, en + 0.5), nn))
        cand = (np.nan_to_num(HB, nan=1.0) < M.CTX["candidate_below"]) & ok[:, None]
        sm = np.zeros((nn, 12), bool)
        sm[np.arange(nn), mi % 12] = True
        for name, cfg in variants.items():
            # durations: seconds-based rules use real seconds; the beat-relative limit uses the local beat length
            T = {"midi": mi, "prev": prev, "next": nxt, "dur": (en - st) if cfg.get("theta") is None else (en - st) / beat_s}
            if cfg.get("theta") is None:
                code = RU.context(T, HB, Haf, beat_s=1.0)
            else:
                # beat-relative PASSING/NEIGHBOR; SUSPENSION/ANTICIPATION keep their seconds limits (dur in beats * local beat_s)
                code_b = RU.context(T, HB, Haf, beat_s=1.0, pn_limit_beats=cfg["theta"])
                code_s = RU.context({**T, "dur": en - st}, HB, Haf, beat_s=1.0)
                code = np.where(np.isin(code_b, (1, 2)), code_b, np.where(np.isin(code_s, (3, 5)), code_s, 0)).astype(np.int8)
            lift = (code > 0) & cand
            acc[name]["sung"].append(lift[cand & sm])
            acc[name]["alt"].append(lift[cand & ~sm])
            dl = (en - st) / beat_s
            for lab, mk in (("<=0.5 beat", dl <= 0.5), ("0.5-1 beat", (dl > 0.5) & (dl <= 1)), (">1 beat", dl > 1)):
                by_dur[name][lab].append(lift[cand & sm & mk[:, None]])
    out = {}
    for name in variants:
        a, b = np.concatenate(acc[name]["sung"]), np.concatenate(acc[name]["alt"])
        out[name] = {"sung_lift": float(a.mean()), "alt_lift": float(b.mean()), "ratio": float(a.mean() / max(b.mean(), 1e-9)),
                     "sung_lift_by_duration": {k: float(np.concatenate(v).mean()) for k, v in by_dur[name].items()}}
    return out


# ================================================================ main


def main() -> int:
    t0 = time.perf_counter()
    srcs = sorted(X.REL.glob("*.mid")) + [X.REL / "metadata.csv"]
    before = {p.name: sha256(p) for p in srcs}
    print("building note table", flush=True)
    Bd = build()
    T = Bd["T"]
    print(f"  notes {len(T['pc'])}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    dev, hold = T["group"] == "dev", T["group"] == "holdout"
    R: Dict[str, Any] = {"experiment": "axis1_pop909_compatibility", "created_utc": datetime.now(timezone.utc).isoformat()}
    R["dataset"] = {"audit": Bd["audit"], "oov_chord_blocks": Bd["oov_blocks"], "in_vocab_chord_blocks": Bd["chord_quality_blocks"], "verification_vs_exp6": Bd["verify"]}
    elig = (T["covered"] >= 0.5)
    R["dataset"]["notes"] = {"total": int(len(T["pc"])), "covered_ge_0.5": int(elig.sum()), "in_vocab_chord": int((elig & (T["dom_q"] != "")).sum()),
                             "oov_chord": int((elig & (T["dom_q"] == "")).sum()), "crosses_change": float(np.mean(T["crosses"][elig])),
                             "root_ambiguous": float(np.mean(T["dom_ambig"][elig & (T["dom_q"] != "")])),
                             "dev": int(dev.sum()), "holdout": int(hold.sum())}
    print("patterns", flush=True)
    cells = {"dev": cell_profiles(T, dev), "holdout": cell_profiles(T, hold)}
    R["cells"] = {g: {k: {kk: vv for kk, vv in v.items() if kk != "per_piece_SR"} if isinstance(v, dict) else v for k, v in c.items()} for g, c in cells.items()}
    fcells = [("maj", 10), ("maj", 11), ("maj", 6), ("maj", 5), ("maj", 2), ("maj", 9), ("maj", 3), ("maj", 1), ("maj", 8),
              ("min", 2), ("min", 5), ("min", 9), ("min", 8), ("min", 1), ("min", 11), ("min", 10), ("dom7", 2), ("dom7", 9), ("dom7", 1), ("dom7", 5), ("sus4", 4), ("power", 3), ("power", 4)]
    R["function"] = {"dev": function_split(T, dev, fcells), "holdout": function_split(T, hold, fcells)}
    R["movement"] = {"dev": movement(T, dev), "holdout": movement(T, hold)}
    R["durations"] = {"dev": durations(T, dev), "holdout": durations(T, hold)}
    print("rule evaluation", flush=True)
    R["static_eval"] = {"dev": static_eval(T, dev, cells["dev"]), "holdout": static_eval(T, hold, cells["holdout"])}
    R["bands_eval"] = bands_eval(T, dev, R["function"]["dev"])
    variants = {**{f"D@{t}BPM": {"tempo": t} for t in TEMPI}, **{f"Dprime_theta{th}": {"tempo": 100, "theta": th} for th in THETAS},
                **{f"Dprime_theta{th}+ESC": {"tempo": 100, "theta": th, "esc": True} for th in THETAS}}
    ctx = {"dev": context_eval(T, dev, variants)}
    # duration selection on dev (pre-registered): maximise PT/NT recall s.t. forgiveness <= current rule at 100 BPM
    base = ctx["dev"]["D@100BPM"]
    elig_th = [th for th in THETAS if ctx["dev"][f"Dprime_theta{th}"]["forgiveness_unexplained_alternatives"] <= base["forgiveness_unexplained_alternatives"] + 1e-12]
    pick = max(elig_th, key=lambda th: ctx["dev"][f"Dprime_theta{th}"]["recall_sung_explained_NCT"]) if elig_th else None
    esc_pick = None
    for th in THETAS:
        r = ctx["dev"][f"Dprime_theta{th}+ESC"]["by_rule"].get("ESCAPE")
        if r and r["precision"] >= 0.90 and r["fp_rate_unexplained_alt"] <= 0.02:
            esc_pick = th
    R["selection"] = {"duration_rule": {"eligible_thetas": elig_th, "selected_theta": pick, "rule": "max dev recall s.t. dev forgiveness <= D@100BPM"},
                      "escape_rule": {"selected_with_theta": esc_pick, "criterion": "precision >= 0.90 and FP on unexplained alternatives <= 2% (dev)"}}
    hold_vars = {"D@100BPM": variants["D@100BPM"], **{k: v for k, v in variants.items() if k.startswith("D@")}}
    if pick is not None:
        hold_vars[f"Dprime_theta{pick}"] = variants[f"Dprime_theta{pick}"]
    if esc_pick is not None:
        hold_vars[f"Dprime_theta{esc_pick}+ESC"] = variants[f"Dprime_theta{esc_pick}+ESC"]
    for th in THETAS:                       # all thetas reported on holdout for transparency (selection already fixed)
        hold_vars[f"Dprime_theta{th}"] = variants[f"Dprime_theta{th}"]
    ctx["holdout"] = context_eval(T, hold, hold_vars)
    if pick is not None:
        a = ctx["holdout"][f"Dprime_theta{pick}"]
        b = ctx["holdout"]["D@100BPM"]
        diffs = {p: a["_per_song_recall"][p] - b["_per_song_recall"][p] for p in a["_per_song_recall"] if p in b["_per_song_recall"]}
        R["selection"]["duration_rule"]["holdout"] = {"recall_gain": a["recall_sung_explained_NCT"] - b["recall_sung_explained_NCT"],
                                                     "forgiveness_change": a["forgiveness_unexplained_alternatives"] - b["forgiveness_unexplained_alternatives"],
                                                     "song_recall_gain_bootstrap": song_bootstrap(diffs),
                                                     "replicates": (a["recall_sung_explained_NCT"] > b["recall_sung_explained_NCT"]) and
                                                                   (a["forgiveness_unexplained_alternatives"] - b["forgiveness_unexplained_alternatives"] <= 0.005)}
    for g in ctx:
        for k in ctx[g]:
            ctx[g][k].pop("_per_song_recall", None)
    R["context_eval"] = ctx
    print("tier-change candidates", flush=True)
    R["tier_selection"] = select_tier_changes(cells["dev"], cells["holdout"])
    if R["tier_selection"]["passing_i_to_iv"]:
        new = {q: v.copy() for q, v in CR.B_IDX.items()}
        for t in R["tier_selection"]["passing_i_to_iv"]:
            q, iv = t["cell"].split("|")
            new[q][int(iv)] = TN.index(t["to"])
        R["tier_selection"]["scenario_check_v"] = scenario_check(new)
    print("synthetic + 63 songs", flush=True)
    syn_vars = {"D@exp6": {}, **{f"Dprime_theta{th}": {"theta": th} for th in THETAS}, **{f"Dprime_theta{th}+ESC": {"theta": th, "esc": True} for th in (0.5,)}}
    R["synthetic_phrases"] = synthetic(syn_vars)
    au_vars = {"D": {}}
    if pick is not None:
        au_vars[f"Dprime_theta{pick}"] = {"theta": pick}
    for th in (0.5, 0.75):
        au_vars.setdefault(f"Dprime_theta{th}", {"theta": th})
    R["audio_63"] = audio_63(au_vars)
    after = {p.name: sha256(p) for p in srcs}
    R["verification"] = {"dataset_files_unchanged": before == after, "dataset_files_hashed": len(before)}
    try:
        R["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        R["git_commit"] = None
    R["code_sha256"] = {p.name: sha256(p) for p in [Path(__file__).resolve(), HERE / "rules.py", HERE / "pop909_extract.py", HERE / "pop909_io.py",
                                                     EXP / "axis1_compatibility_logic" / "compat_rules.py", EXP / "axis1_compatibility_logic" / "melodic_context.py"]}
    R["seconds"] = time.perf_counter() - t0
    ARCH.mkdir(parents=True, exist_ok=True)
    keep = ["pid", "group", "on", "off", "dur", "ioi", "midi", "pc", "iv", "dom_q", "dom_root", "dom_oov", "dom_ambig", "covered", "crosses", "downbeat", "strong",
            "key_tonic", "key_mode", "prev", "next"]
    np.savez_compressed(ARCH / "notes.npz", **{k: T[k] for k in keep}, sung_tb=T["tb"][np.arange(len(T["pc"])), T["pc"]],
                        HA_sung=T["HA"][np.arange(len(T["pc"])), T["pc"]], HB_sung=T["HB"][np.arange(len(T["pc"])), T["pc"]])
    R["archive_sha256"] = {"notes.npz": sha256(ARCH / "notes.npz")}
    (HERE / "results.json").write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    print(f"done in {R['seconds']:.0f}s; dataset unchanged: {before == after}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
