"""
Axis 1 Experiment 6 — compatibility rules and melodic context audit (protocol.md).

Usage, from the repo root:
    venv/bin/python -I ml/experiments/axis1_compatibility_logic/axis1_compatibility_logic.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import platform
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXP = HERE.parent
for p in (HERE, EXP / "axis1_chord_compatibility", EXP / "axis1_hybrid_chroma_chords", EXP / "axis1_global_context", EXP / "axis1_real_chord_validation", REPO / "backend"):
    sys.path.insert(0, str(p))
warnings.filterwarnings("ignore", message=r".*encountered in matmul")
warnings.filterwarnings("ignore", message=r"Mean of empty slice")
warnings.filterwarnings("ignore", message=r"invalid value encountered")

import compat_rules as CR  # noqa: E402
import scenarios as SC  # noqa: E402
import melodic_context as MC  # noqa: E402
import chord_model as M  # noqa: E402
import hybrid_model as HM  # noqa: E402
import global_context_model as G  # noqa: E402
import axis1_chord_compatibility as X2  # noqa: E402
import validate_annotations as VA  # noqa: E402

MAIN = REPO / "data" / "main_data"
ARCH = REPO / "data" / "experiment_archives" / "axis1_compatibility_logic"
HOOK = REPO / "data" / "experiment_archives" / "axis1_real_chord_validation" / "hooktheory_aligned.csv"
SEED = 20261128
VOC = G.VOCAB
TN = CR.TNAME
TV = CR.TV


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def tier_of_value(x: float) -> str:
    return TN[int(np.argmin(np.abs(TV - x)))]


# ================================================================ 1. table audit


def table_audit() -> Dict[str, Any]:
    rows = []
    for q in CR.QUALS:
        for iv in range(12):
            a = CR.audit_cell(q, iv, int(CR.A_IDX[q][iv]))
            rows.append({"quality": q, "interval": iv, "name": CR.IV_NAME[iv], "A": TN[a["existing"]], "B": TN[int(CR.B_IDX[q][iv])],
                         "cst_range": f"{TN[a['worst']]}..{TN[a['best']]}", "class": a["class"], "in_scale_of": a["in_scale_of"], "blues_licence": a["blues"],
                         "avoid_semitone_above_chord_tone": a["avoid_semitone_above_chord_tone"],
                         "readings": {k: TN[v] for k, v in a["readings"].items()}})
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    return {"rows": rows, "class_counts": counts, "B_changes": [{k: v for k, v in c.items() if k != "readings"} | {"readings": {k: TN[v] for k, v in c["readings"].items()}} for c in CR.B_CHANGES],
            "readings_per_quality": {q: CR.readings(q) for q in CR.QUALS}}


# ================================================================ 2. scenarios


def eval_scenarios() -> Dict[str, Any]:
    out = []
    for s in SC.scenarios():
        q, r, iv = s["quality"], s["root"], (s["sung"] - s["root"]) % 12
        a, b = TN[int(CR.A_IDX[q][iv])], TN[int(CR.B_IDX[q][iv])]
        best, worst = CR.BAND[q][0][iv], CR.BAND[q][1][iv]
        band = [TN[worst], TN[best]]
        dk = TN[CR.D_key_tier(q, r, iv, s["key"])]
        acc = set(s["acceptable"])
        band_tiers = {TN[t] for t in range(best, worst + 1)}
        out.append({**s, "interval": CR.IV_NAME[iv], "A": a, "B": b, "C_band": band, "D_key": dk,
                    "pass_A": a in acc, "pass_B": b in acc, "pass_Dkey": dk in acc,
                    "C_flags_ambiguity": len(band_tiers & acc) >= 2 if s["ambiguous"] else None, "C_band_contains_acceptable": bool(band_tiers & acc)})
    res: Dict[str, Any] = {"cases": out, "summary": {}}
    for subset, f in (("definitive", lambda x: not x["ambiguous"]), ("ambiguous", lambda x: x["ambiguous"])):
        xs = [x for x in out if f(x)]
        res["summary"][subset] = {"n": len(xs), **{k: sum(x[f"pass_{k}"] for x in xs) for k in ("A", "B", "Dkey")}}
        if subset == "ambiguous":
            res["summary"][subset]["C_flags"] = sum(bool(x["C_flags_ambiguity"]) for x in xs)
    cats = sorted({x["category"] for x in out})
    res["by_category"] = {c: {"n": sum(1 for x in out if x["category"] == c and not x["ambiguous"]),
                              **{k: sum(x[f"pass_{k}"] for x in out if x["category"] == c and not x["ambiguous"]) for k in ("A", "B", "Dkey")}} for c in cats}
    br = []
    for b in SC.breadth():
        for name, idx in (("A", CR.A_IDX), ("B", CR.B_IDX)):
            v = CR.tier_vec(idx, b["quality"], b["root"])
            n2 = int(np.sum(v >= 2 / 3 - 1e-9))
            br.append({"id": b["id"], "variant": name, "count_T1_T2": n2, "expected": [b["min"], b["max"]], "pass": b["min"] <= n2 <= b["max"],
                       "pcs_T1_T2": [M.PC_NAMES[p] for p in np.flatnonzero(v >= 2 / 3 - 1e-9)], "why": b["why"]})
        if b["key"] is not None:
            v = np.array([TV[CR.D_key_tier(b["quality"], b["root"], (p - b["root"]) % 12, b["key"])] for p in range(12)])
            n2 = int(np.sum(v >= 2 / 3 - 1e-9))
            br.append({"id": b["id"], "variant": "D_key", "count_T1_T2": n2, "expected": [b["min"], b["max"]], "pass": b["min"] <= n2 <= b["max"],
                       "pcs_T1_T2": [M.PC_NAMES[p] for p in np.flatnonzero(v >= 2 / 3 - 1e-9)], "why": b["why"]})
    res["breadth"] = br
    return res


# ================================================================ 3. merged and equivalent sets


def merged_sets() -> Dict[str, Any]:
    out = {"merged": [], "equivalent_unmodelled": []}
    for k, m in enumerate(VOC.members):
        if len(m) < 2:
            continue
        ptsA = np.array([CR.tier_vec(CR.A_IDX, q, r) for q, r in m])
        ptsB = np.array([CR.tier_vec(CR.B_IDX, q, r) for q, r in m])
        for pc in range(12):
            if ptsA[:, pc].max() - ptsA[:, pc].min() > 1e-9 or ptsB[:, pc].max() - ptsB[:, pc].min() > 1e-9:
                out["merged"].append({"set": VOC.names[k], "pc": M.PC_NAMES[pc],
                                      "interpretations": {f"{M.PC_NAMES[r]}{M.QUALITY_SUFFIX[q]}": f"{TN[int(CR.A_IDX[q][(pc - r) % 12])]} ({CR.IV_NAME[(pc - r) % 12]})" for q, r in m},
                                      "A_mean": float(ptsA[:, pc].mean()), "B_mean": float(ptsB[:, pc].mean()), "B_spread": float(ptsB[:, pc].max() - ptsB[:, pc].min())})
    for name, ct, q_mod, shift in (("C6 = Am7", {0, 4, 7, 9}, "min7", 9), ("Cm6 = Am7b5", {0, 3, 7, 9}, "hdim7", 9)):
        for pc in range(12):
            modelled = int(CR.B_IDX[q_mod][(pc - shift) % 12])
            best, worst = CR.cst_range_ct(ct, pc)
            if not (best <= modelled <= worst):
                out["equivalent_unmodelled"].append({"pair": name, "pc": M.PC_NAMES[pc], "as_modelled_quality": TN[modelled],
                                                     "cst_range_as_6_chord": f"{TN[worst]}..{TN[best]}"})
    return out


# ================================================================ 4. weighted hypotheses


HYP = [
    ("agreement: C (0.6) + Cmaj7 (0.4)", [(0, "maj", 0.6), (0, "maj7", 0.4)]),
    ("major/minor conflict: C (0.5) + Cm (0.5)", [(0, "maj", 0.5), (0, "min", 0.5)]),
    ("power ambiguity: C5 (1.0)", [(0, "power", 1.0)]),
    ("power vs triads: C5 (0.5) + C (0.25) + Cm (0.25)", [(0, "power", 0.5), (0, "maj", 0.25), (0, "min", 0.25)]),
    ("same set, two readings: Am7 (1.0) vs C6 reading (not modelled)", [(9, "min7", 1.0)]),
    ("correct chord low weight: F#m (0.8, wrong) + D (0.2, true)", [(6, "min", 0.8), (2, "maj", 0.2)]),
    ("wrong chord high weight: G#maj7 (0.9) + F#m (0.1, true)", [(8, "maj7", 0.9), (6, "min", 0.1)]),
    ("relative pair: C (0.5) + Am (0.5)", [(0, "maj", 0.5), (9, "min", 0.5)]),
]


def weighted() -> List[Dict]:
    out = []
    for name, hs in HYP:
        w = np.array([x[2] for x in hs])
        for label, idx in (("A", CR.A_IDX), ("B", CR.B_IDX)):
            pts = np.array([CR.tier_vec(idx, q, r) for r, q, _ in hs])
            H = w @ pts
            lo = w @ np.array([CR.band_vec(q, r)[0] for r, q, _ in hs])
            hi = w @ np.array([CR.band_vec(q, r)[1] for r, q, _ in hs])
            strong = [i for i, x in enumerate(w) if x >= 0.1]
            ispread = pts[strong].max(0) - pts[strong].min(0)
            out.append({"case": name, "variant": label, "H": {M.PC_NAMES[p]: round(float(H[p]), 3) for p in range(12)},
                        "rule_band": {M.PC_NAMES[p]: [round(float(lo[p]), 3), round(float(hi[p]), 3)] for p in range(12)},
                        "identity_spread": {M.PC_NAMES[p]: round(float(ispread[p]), 3) for p in range(12)}})
    return out


# ================================================================ 5. melodic context on generated phrases


def phrase_eval(n_phr: int = 300) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED)
    rows = []
    gen_vs_tb = {}
    for pi in range(n_phr):
        P = MC.make_phrase(rng)
        notes = P["notes"]
        st = np.array([x[0] for x in notes])
        en = np.array([x[1] for x in notes])
        mi = np.array([x[2] for x in notes])
        Wb = MC.windows(P["chords"], st, en, CR.B_IDX)
        _, code_old = MC.existing_rules(st, en, mi, Wb)
        _, code_new = MC.revised_rules(st, en, mi, Wb)
        tup = [(a, b, m) for a, b, m, _ in notes]
        for i, nt in enumerate(notes):
            tb_sung = MC.textbook(tup, P["chords"], i)
            gen_vs_tb[(nt[3], tb_sung)] = gen_vs_tb.get((nt[3], tb_sung), 0) + 1
            cm = MC.cand_midi(int(mi[i]))
            for c in range(12):
                h = Wb["inst"][i, c]
                if h >= MC.CAND:
                    continue
                tb = MC.textbook(tup, P["chords"], i, int(cm[c]))
                rows.append({"phrase": pi, "i": i, "pc": c, "sung": c == mi[i] % 12, "gen": nt[3] if c == mi[i] % 12 else "", "tb": tb, "dur": float(en[i] - st[i]),
                             "beat": P["beat"], "H": float(h), "old": code_old[i, c].split("+")[0] if code_old[i, c] else "",
                             "old_crosses": "CROSSES_CHANGE" in code_old[i, c], "new": code_new[i, c]})
    valid_types = ("PT", "NT", "SUS", "RET", "APP", "ESC", "ANT")
    res: Dict[str, Any] = {"phrases": n_phr, "candidates": len(rows), "generator_vs_textbook": {f"{a}->{b}": v for (a, b), v in sorted(gen_vs_tb.items())},
                           "textbook_class_counts": {}, "rules": {}}
    tbs = np.array([r["tb"] for r in rows])
    for t in set(tbs):
        res["textbook_class_counts"][t] = int(np.sum(tbs == t))
    unexpl = tbs == "UNEXPLAINED"
    valid = np.isin(tbs, valid_types)
    for col, rules in (("old", ("PASSING", "NEIGHBOR", "SUSPENSION", "STEP_RESOLUTION", "ANTICIPATION")), ("new", ("PASSING", "NEIGHBOR", "SUSPENSION", "APPOGGIATURA", "ANTICIPATION"))):
        codes = np.array([r[col] for r in rows])
        for rule in rules:
            f = codes == rule
            res["rules"][f"{col}:{rule}"] = {"fired": int(f.sum()), "precision_vs_textbook": float(np.mean(valid[f])) if f.any() else None,
                                             "fp_rate_on_unexplained": float(np.mean(f[unexpl])), "fires_on_unexplained": int((f & unexpl).sum()),
                                             "by_textbook_class": {t: int(np.sum(f & (tbs == t))) for t in sorted(set(tbs)) if np.sum(f & (tbs == t))}}
        anyf = codes != ""
        res["rules"][f"{col}:ANY"] = {"fired": int(anyf.sum()), "precision_vs_textbook": float(np.mean(valid[anyf])) if anyf.any() else None,
                                      "fp_rate_on_unexplained": float(np.mean(anyf[unexpl])), "recall_on_valid": float(np.mean(anyf[valid]))}
    cr = np.array([r["old_crosses"] for r in rows])
    res["rules"]["old:CROSSES_CHANGE"] = {"fired": int(cr.sum()), "precision_vs_textbook": float(np.mean(valid[cr])) if cr.any() else None,
                                          "fp_rate_on_unexplained": float(np.mean(cr[unexpl])), "fires_on_unexplained": int((cr & unexpl).sum())}
    # recall per textbook type, old vs new (any rule)
    res["recall_by_type"] = {}
    for t in valid_types:
        mk = tbs == t
        if mk.any():
            res["recall_by_type"][t] = {"n": int(mk.sum()), "old_any": float(np.mean(np.array([r["old"] != "" or r["old_crosses"] for r in rows])[mk])),
                                        "new_any": float(np.mean(np.array([r["new"] != "" for r in rows])[mk]))}
    # duration: sustained unexplained dissonances (> 1 beat) forgiven?
    dur_beats = np.array([r["dur"] / r["beat"] for r in rows])
    for lab, mk in (("unexplained_short(<=0.5 beat)", unexpl & (dur_beats <= 0.5 + 1e-9)), ("unexplained_long(>=1 beat)", unexpl & (dur_beats >= 1 - 1e-9))):
        res.setdefault("duration", {})[lab] = {"n": int(mk.sum()), "old_lift_rate": float(np.mean(np.array([r["old"] != "" or r["old_crosses"] for r in rows])[mk])) if mk.any() else None,
                                               "new_lift_rate": float(np.mean(np.array([r["new"] != "" for r in rows])[mk])) if mk.any() else None}
    # sung vs alternatives (phrase melodies are by construction musical)
    sung = np.array([r["sung"] for r in rows])
    for col in ("old", "new"):
        lif = np.array([(r[col] != "") or (col == "old" and r["old_crosses"]) for r in rows])
        res.setdefault("sung_vs_alt", {})[col] = {"sung_lift": float(np.mean(lif[sung])) if sung.any() else None, "alt_lift": float(np.mean(lif[~sung]))}
    return res, rows


# ================================================================ 6. Hooktheory excerpts (labels fixed)


def hooktheory_eval() -> Dict[str, Any]:
    rows, errs = VA.validate(HOOK)
    assert not errs
    by_song: Dict[str, List] = {}
    for r in rows:
        ch = r["chord"]
        if ch["kind"] != "chord" or len(ch["pcs"]) < 2:
            continue
        by_song.setdefault(r["song_id"], []).append((r["start"], r["end"], ch["root"], ch["quality"], r["key_parsed"], r["chord_label"]))
    notes_out = []
    tb_rows = []
    for s, chs in sorted(by_song.items()):
        with np.load(MAIN / s / "notes.npz", allow_pickle=False) as z:
            st, en = z["start_time_s"].astype(float), z["end_time_s"].astype(float)
            mi = z["target_midi_note"].astype(int)
        chords = [(a, b, r, q) for a, b, r, q, _, _ in chs if q is not None]
        oov = [(a, b) for a, b, r, q, _, _ in chs if q is None]
        keep = []
        for i in range(len(st)):
            d = en[i] - st[i]
            cov = sum(max(0.0, min(en[i], b) - max(st[i], a)) for a, b, _, _ in chords)
            bad = sum(max(0.0, min(en[i], b) - max(st[i], a)) for a, b in oov)
            if d > 0 and cov >= 0.8 * d and bad == 0:
                keep.append(i)
        if not keep:
            continue
        keep = np.array(keep)
        # context needs neighbours: evaluate on contiguous runs inside the annotated span
        sti, eni, mii = st[keep], en[keep], mi[keep]
        WA = MC.windows(chords, sti, eni, CR.A_IDX)
        WB = MC.windows(chords, sti, eni, CR.B_IDX)
        _, old = MC.existing_rules(sti, eni, mii, WB)
        _, new = MC.revised_rules(sti, eni, mii, WB)
        tup = [(a, b, m) for a, b, m in zip(sti, eni, mii)]
        for j, i in enumerate(keep):
            pc = mii[j] % 12
            # band at the sung pc: overlap-weighted over chords in the note
            lo = hi = 0.0
            tot = 0.0
            for a, b, r, q in chords:
                o = min(eni[j], b) - max(sti[j], a)
                if o > 0:
                    l_, h_ = CR.band_vec(q, r)
                    lo += o * l_[pc]
                    hi += o * h_[pc]
                    tot += o
            lab = [f"{M.PC_NAMES[r]}{M.QUALITY_SUFFIX[q]}" for a, b, r, q in chords if min(eni[j], b) - max(sti[j], a) > 0]
            tb = MC.textbook(tup, chords, j)
            notes_out.append({"song": s, "start": float(sti[j]), "end": float(eni[j]), "dur": float(eni[j] - sti[j]), "sung": M.PC_NAMES[pc], "chords": "/".join(dict.fromkeys(lab)),
                              "H_A": float(WA["inst"][j, pc]), "H_B": float(WB["inst"][j, pc]), "band_lo": lo / tot, "band_hi": hi / tot,
                              "old_code": old[j, pc].split("+")[0] if old[j, pc] else "", "old_crosses": "CROSSES_CHANGE" in old[j, pc], "new_code": new[j, pc], "textbook": tb})
            for c in range(12):
                if WB["inst"][j, c] < MC.CAND:
                    tb_rows.append({"song": s, "sung": c == pc, "old": (old[j, c].split("+")[0] if old[j, c] else ""), "old_crosses": "CROSSES_CHANGE" in old[j, c],
                                    "new": new[j, c], "tb": MC.textbook(tup, chords, j, int(MC.cand_midi(int(mii[j]))[c]))})
    nr = notes_out
    H_A, H_B = np.array([x["H_A"] for x in nr]), np.array([x["H_B"] for x in nr])
    w = np.array([x["dur"] for x in nr])
    res: Dict[str, Any] = {"songs": len({x["song"] for x in nr}), "notes": len(nr), "seconds": float(w.sum()),
                           "sung_tier_share_A": {t: float(np.average([tier_of_value(x) == t for x in H_A], weights=w)) for t in TN},
                           "sung_tier_share_B": {t: float(np.average([tier_of_value(x) == t for x in H_B], weights=w)) for t in TN},
                           "notes_changed_A_to_B": int(np.sum(np.abs(H_B - H_A) > 1e-9)), "time_share_changed": float(np.sum(w[np.abs(H_B - H_A) > 1e-9]) / w.sum()),
                           "mean_band_width_sung": float(np.average(np.array([x["band_hi"] - x["band_lo"] for x in nr]), weights=w)),
                           "uncertain_share(band>=1/3)": float(np.average(np.array([x["band_hi"] - x["band_lo"] >= 1 / 3 - 1e-9 for x in nr]), weights=w))}
    # sung dissonances (H_B < 0.5): textbook classes and rule lifts
    dis = [x for x in nr if x["H_B"] < 0.5]
    res["sung_dissonant_notes"] = {"n": len(dis), "seconds": float(sum(x["dur"] for x in dis)),
                                   "textbook": {t: sum(1 for x in dis if x["textbook"] == t) for t in sorted({x["textbook"] for x in dis})},
                                   "old_lifted": sum(1 for x in dis if x["old_code"] or x["old_crosses"]), "new_lifted": sum(1 for x in dis if x["new_code"]),
                                   "old_codes": {k: sum(1 for x in dis if x["old_code"] == k) for k in sorted({x["old_code"] for x in dis}) if k},
                                   "new_codes": {k: sum(1 for x in dis if x["new_code"] == k) for k in sorted({x["new_code"] for x in dis}) if k},
                                   "old_crosses": sum(1 for x in dis if x["old_crosses"])}
    sung = np.array([r["sung"] for r in tb_rows])
    tbs = np.array([r["tb"] for r in tb_rows])
    unexpl = tbs == "UNEXPLAINED"
    for col in ("old", "new"):
        codes = np.array([r[col] for r in tb_rows])
        rules = sorted({c for c in codes if c})
        res.setdefault("lift_sung_vs_alt", {})[col] = {r_: {"sung": float(np.mean(codes[sung] == r_)), "alt": float(np.mean(codes[~sung] == r_)),
                                                            "ratio": (float(np.mean(codes[sung] == r_)) / max(float(np.mean(codes[~sung] == r_)), 1e-9)),
                                                            "fires_on_unexplained_share": float(np.mean(unexpl[codes == r_])) if np.any(codes == r_) else None}
                                                       for r_ in rules}
    cr = np.array([r["old_crosses"] for r in tb_rows])
    res["lift_sung_vs_alt"]["old"]["CROSSES_CHANGE"] = {"sung": float(np.mean(cr[sung])), "alt": float(np.mean(cr[~sung])),
                                                        "ratio": float(np.mean(cr[sung])) / max(float(np.mean(cr[~sung])), 1e-9),
                                                        "fires_on_unexplained_share": float(np.mean(unexpl[cr])) if cr.any() else None}
    # listening candidates
    cand = []
    for x in nr:
        reasons = []
        if abs(x["H_B"] - x["H_A"]) > 1e-9:
            reasons.append("A->B tier change")
        if x["band_hi"] - x["band_lo"] >= 2 / 3 - 1e-9 and x["dur"] >= 0.3:
            reasons.append("style/function-dependent cell")
        if x["H_B"] <= 1 / 3 + 1e-9 and x["dur"] >= 0.5:
            reasons.append("sustained low-tier note")
        if (x["old_code"] or x["old_crosses"]) != bool(x["new_code"]) and x["H_B"] < 0.5:
            reasons.append("context rules disagree")
        if reasons:
            cand.append({**x, "reasons": reasons})
    cand.sort(key=lambda x: (-len(x["reasons"]), -x["dur"]))
    res["listening_candidates_n"] = len(cand)
    return res, nr, cand


# ================================================================ 7. all 63 songs (predicted chords)


def all_songs() -> Dict[str, Any]:
    sel = json.loads((REPO / "data" / "dataset_selections.json").read_text())["songs"]
    songs = sorted(sel)
    TA, TB = CR.vocab_matrices(VOC, CR.A_IDX), CR.vocab_matrices(VOC, CR.B_IDX)
    lo_m, hi_m, spread_m = CR.vocab_bands(VOC, CR.B_IDX)
    assert np.allclose(TA, VOC.tier_values), "table A does not reproduce experiment 2's merged tier values"
    agg: Dict[str, List] = {k: [] for k in ("HA", "HB", "dur", "pc", "domq", "Atier", "lo", "hi", "old", "new", "oldPN", "song", "start", "status")}
    alt = {"old": [], "new": [], "oldPN": []}
    alt_sung = []
    for s in songs:
        h, n = X2.load_song(s)
        t = h["chroma_frame_times_s"].astype(float)
        edges = M.beat_segments(t, h["beat_times_s"].astype(float))
        v = M.segment_mean_chroma(h["other_chroma_cens"].astype(float), t, edges)
        L = G.local_state(v)
        W0 = G.chord_weights(L)
        st, en = n["start_time_s"].astype(float), n["end_time_s"].astype(float)
        mi = n["target_midi_note"].astype(int)
        pc = mi % 12
        nn = len(pc)

        def agg_win(segH, a, b):
            return HM.aggregate(segH, HM.note_weights(edges, a, b), nn)
        segA, segB = np.nan_to_num(W0) @ TA, np.nan_to_num(W0) @ TB
        valid = ~np.isnan(W0[:, 0])
        segA[~valid] = np.nan
        segB[~valid] = np.nan
        segLo, segHi = np.nan_to_num(W0) @ lo_m, np.nan_to_num(W0) @ hi_m
        segLo[~valid] = np.nan
        segHi[~valid] = np.nan
        coo = HM.note_weights(edges, st, en)
        HA, HB = HM.aggregate(segA, coo, nn), HM.aggregate(segB, coo, nn)
        Lo, Hi = HM.aggregate(segLo, coo, nn), HM.aggregate(segHi, coo, nn)
        cw = M.CTX["context_window_s"]
        mid = 0.5 * (st + en)
        Wd = {"inst": np.nan_to_num(HB), "before": np.nan_to_num(agg_win(segB, st - cw, st)), "after": np.nan_to_num(agg_win(segB, en, en + cw)),
              "half1": np.nan_to_num(agg_win(segB, st, mid)), "half2": np.nan_to_num(agg_win(segB, mid, en))}
        top = G.top_of(W0)
        d1 = HM.dominant_segment(HM.note_weights(edges, st, mid), nn)
        d2 = HM.dominant_segment(HM.note_weights(edges, mid, en), nn)
        Wd["crosses"] = (top[d1] != top[d2]) & (top[d1] >= 0) & (top[d2] >= 0) & (L.status[d1] == G.CHORD) & (L.status[d2] == G.CHORD)
        _, old = MC.existing_rules(st, en, mi, Wd)
        _, new = MC.revised_rules(st, en, mi, Wd)
        dom = HM.dominant_segment(coo, nn)
        domtop = top[dom]
        Atier = np.array([int(VOC.tier_index_first[domtop[i]][pc[i]]) if domtop[i] >= 0 else -1 for i in range(nn)])
        ok = ~np.isnan(HA[:, 0])
        idx = np.arange(nn)
        oc = np.vectorize(lambda c: c.split("+")[0] if c else "")(old)
        ocr = np.vectorize(lambda c: "CROSSES_CHANGE" in c)(old)
        oldany = (oc != "") | ocr
        oldPN = np.isin(oc, ["PASSING", "NEIGHBOR"])
        newany = new != ""
        agg["HA"].append(HA[ok][:, :])
        agg["HB"].append(HB[ok])
        agg["dur"].append((en - st)[ok])
        agg["pc"].append(pc[ok])
        agg["domq"].append(np.array(["+".join(VOC.qualities[k]) if k >= 0 else "abstain" for k in domtop])[ok])
        agg["Atier"].append(Atier[ok])
        agg["lo"].append(Lo[ok])
        agg["hi"].append(Hi[ok])
        agg["old"].append(oldany[idx, pc][ok])
        agg["new"].append(newany[idx, pc][ok])
        agg["oldPN"].append(oldPN[idx, pc][ok])
        agg["song"].append(np.array([s] * int(ok.sum()), dtype=object))
        agg["start"].append(st[ok])
        agg["status"].append(np.array([G.STATUS_NAMES[int(x)] for x in L.status[dom]])[ok])
        candm = (HB < MC.CAND) & ok[:, None]
        for col, arr in (("old", oldany), ("new", newany), ("oldPN", oldPN)):
            alt[col].append(arr[candm])
        sm = np.zeros_like(candm)
        sm[idx, pc] = True
        alt_sung.append(sm[candm])
        print(f"  {s}", flush=True)
    A = {k: np.concatenate(v) for k, v in agg.items()}
    HAs, HBs = A["HA"][np.arange(len(A["pc"])), A["pc"]], A["HB"][np.arange(len(A["pc"])), A["pc"]]
    w = A["dur"]
    d = np.abs(HBs - HAs)
    res: Dict[str, Any] = {"songs": len(songs), "notes": int(len(w))}
    q = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in (5, 25, 50, 75, 95)}  # noqa: E731
    res["sung_H"] = {"A": {"mean": float(np.average(HAs, weights=w)), **q(HAs)}, "B": {"mean": float(np.average(HBs, weights=w)), **q(HBs)}}
    res["sung_change"] = {"share_notes_changed": float(np.mean(d > 1e-9)), "share_ge_0.1": float(np.mean(d >= 0.1)), "share_ge_1/3": float(np.mean(d >= 1 / 3 - 1e-9)),
                          "mean_abs_dH": float(d.mean()), "mean_abs_dH_all_12": float(np.mean(np.abs(A["HB"] - A["HA"])))}
    res["by_A_tier_of_top_chord"] = {TN[t]: {"notes": int(np.sum(A["Atier"] == t)), "mean_H_A": float(np.mean(HAs[A["Atier"] == t])), "mean_H_B": float(np.mean(HBs[A["Atier"] == t])),
                                             "changed": float(np.mean(d[A["Atier"] == t] > 1e-9))} for t in range(4)}
    for lab, mk in (("power_top_chord", A["domq"] == "power"), ("sus_top_chord", A["domq"] == "sus2+sus4"), ("dim_top_chord", A["domq"] == "dim"), ("other", ~np.isin(A["domq"], ["power", "sus2+sus4", "dim"]))):
        res.setdefault("by_top_quality", {})[lab] = {"notes": int(mk.sum()), "mean_H_A": float(np.mean(HAs[mk])), "mean_H_B": float(np.mean(HBs[mk])),
                                                     "share_changed": float(np.mean(d[mk] > 1e-9)), "mean_band_width": float(np.nanmean((A["hi"] - A["lo"])[np.arange(len(w)), A["pc"]][mk]))}
    edges_d = (0, 0.1, 0.2, 0.4, 0.8, np.inf)
    b = np.clip(np.searchsorted(edges_d, w, side="right") - 1, 0, 4)
    for i in range(5):
        mk = b == i
        res.setdefault("by_duration", {})[f"[{edges_d[i]:g},{edges_d[i + 1]:g})"] = {"notes": int(mk.sum()), "mean_H_B": float(np.mean(HBs[mk])),
                                                                                       "share_H_B_le_1/3": float(np.mean(HBs[mk] <= 1 / 3 + 1e-9)),
                                                                                       "old_ctx_lift_sung": float(np.mean(A["old"][mk])), "new_ctx_lift_sung": float(np.mean(A["new"][mk])),
                                                                                       "oldPN_lift_sung": float(np.mean(A["oldPN"][mk]))}
    for name, M_ in (("A", A["HA"]), ("B", A["HB"])):
        res.setdefault("breadth", {})[name] = {"pcs_ge_0.5": float(np.mean(np.sum(M_ >= 0.5, 1))), "pcs_ge_0.75": float(np.mean(np.sum(M_ >= 0.75, 1))),
                                               "share_notes_ge10_pcs_ge_0.5": float(np.mean(np.sum(M_ >= 0.5, 1) >= 10)),
                                               "share_notes_no_pc_le_1/3": float(np.mean(np.sum(M_ <= 1 / 3 + 1e-9, 1) == 0))}
    bw = (A["hi"] - A["lo"])[np.arange(len(w)), A["pc"]]
    res["C_band_sung"] = {"mean_width": float(np.nanmean(bw)), "share_width_ge_1/3": float(np.nanmean(bw >= 1 / 3 - 1e-9)), "share_width_ge_2/3": float(np.nanmean(bw >= 2 / 3 - 1e-9))}
    sa = np.concatenate(alt_sung)
    res["context_lift_sung_vs_alt"] = {}
    for col in ("old", "new", "oldPN"):
        a_ = np.concatenate(alt[col])
        res["context_lift_sung_vs_alt"][col] = {"sung": float(np.mean(a_[sa])), "alt": float(np.mean(a_[~sa])), "ratio": float(np.mean(a_[sa]) / max(np.mean(a_[~sa]), 1e-9))}
    # plausible but penalized / broadly permissive
    pen = (HBs <= 1 / 3 + 1e-9) & (w >= 0.4)
    res["sustained_low_tier_sung"] = {"share_notes": float(np.mean(pen)), "by_status": {s_: float(np.mean(pen[A["status"] == s_])) for s_ in ("CHORD", "LOW_EVIDENCE")}}
    ex = np.flatnonzero(pen)
    rng = np.random.default_rng(SEED)
    pick = rng.choice(ex, size=min(12, ex.size), replace=False) if ex.size else []
    res["examples_sustained_low_tier"] = [{"song": str(A["song"][i]), "start": round(float(A["start"][i]), 2), "dur": round(float(w[i]), 2), "sung": M.PC_NAMES[A["pc"][i]],
                                           "top_chord_quality": str(A["domq"][i]), "status": str(A["status"][i]), "H_B": round(float(HBs[i]), 3),
                                           "band": [round(float(A["lo"][i][A["pc"][i]]), 3), round(float(A["hi"][i][A["pc"][i]]), 3)]} for i in pick]
    return res


# ================================================================ main


def main() -> int:
    t0 = datetime.now(timezone.utc)
    srcs = sorted(MAIN.glob("*/harmony.npz")) + sorted(MAIN.glob("*/notes.npz"))
    before = {str(p.relative_to(REPO)): sha256(p) for p in srcs}
    R: Dict[str, Any] = {"experiment": "axis1_compatibility_logic", "created_utc": t0.isoformat()}
    print("1 table audit", flush=True)
    R["table_audit"] = table_audit()
    print("2 scenarios", flush=True)
    R["scenarios"] = eval_scenarios()
    print("3 merged sets", flush=True)
    R["merged_sets"] = merged_sets()
    print("4 weighted hypotheses", flush=True)
    R["weighted_hypotheses"] = weighted()
    print("5 phrases", flush=True)
    R["phrases"], prow = phrase_eval()
    print("6 hooktheory", flush=True)
    R["hooktheory"], hnotes, cands = hooktheory_eval()
    print("7 all songs", flush=True)
    R["all_songs"] = all_songs()
    after = {str(p.relative_to(REPO)): sha256(p) for p in srcs}
    ARCH.mkdir(parents=True, exist_ok=True)
    arch = {}
    for name, rows in (("phrase_candidates.csv.gz", prow), ("hooktheory_notes.csv.gz", hnotes), ("listening_candidates.csv.gz", cands)):
        keys = list(rows[0].keys())
        with gzip.open(ARCH / name, "wt", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
        arch[name] = sha256(ARCH / name)
    R["listening_candidates_top"] = [{k: c[k] for k in ("song", "start", "end", "dur", "sung", "chords", "H_A", "H_B", "band_lo", "band_hi", "old_code", "new_code", "textbook", "reasons")}
                                     for c in cands[:25]]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        commit = None
    R["provenance"] = {"git_commit": commit, "python": platform.python_version(), "numpy": np.__version__,
                       "code_sha256": {str(p.relative_to(REPO)): sha256(p) for p in [Path(__file__).resolve(), HERE / "compat_rules.py", HERE / "scenarios.py", HERE / "melodic_context.py",
                                                                                     EXP / "axis1_chord_compatibility" / "chord_model.py"]},
                       "hooktheory_csv_sha256": sha256(HOOK), "archive_sha256": {f"data/experiment_archives/axis1_compatibility_logic/{k}": v for k, v in arch.items()},
                       "license_note": "hooktheory-derived rows are CC BY-NC-SA 3.0; archived outside Git"}
    R["verification"] = {"source_files_unchanged": before == after, "source_files": len(before), "table_A_reproduces_exp2_vocab_tiers": True}
    (HERE / "results.json").write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    print("done; sources unchanged:", before == after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
