#!/usr/bin/env python3
"""
CASD (Koops et al. 2019): four expert annotations per song on a shared beat grid. Annotation-only analysis:

  A  pairwise agreement at several levels (exact label, pitch-class set, root, family, reduced chord, bass, boundaries)
  B  empirical per-beat distributions; annotator detail profiles
  C  disagreement taxonomy (what kind of chord disagreement it is)
  E  compatibility impact: frozen Table B vectors of each expert and their mixture, over all 12 pitch classes

Writes results/casd_ambiguity.json. Evaluation of recognizer weights against expert mixtures (D) is in casd_weights.py.
"""
from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict

import numpy as np

import common as C

# Annotation errors found in this dataset (see the transposition check in the report): excluded annotations.
EXCLUDED = {(99, "A1"): "transposed by one semitone against all three other experts (0.0 root agreement as written, 0.79-0.84 at -1 semitone)"}


def pairs(s):
    return list(itertools.combinations(range(len(s["labels"])), 2))


def load():
    songs = []
    for f in sorted(C.CASD_JAMS.glob("*.jams"), key=lambda p: int(p.stem)):
        j = json.load(open(f))
        A = j["annotations"]
        times = np.array([d["time"] for d in A[0]["data"]])
        durs = np.array([d["duration"] for d in A[0]["data"]])
        labels = [[d["value"] for d in a["data"]] for a in A]
        meta = [{"id": a["annotation_metadata"]["annotator"]["id"], "instrument": a["annotation_metadata"]["annotator"]["instrument"],
                 "difficulty": (a.get("sandbox") or {}).get("reported_difficulty"), "minutes": (a.get("sandbox") or {}).get("reported_time")}
                for a in A]
        keep = [i for i, m in enumerate(meta) if (int(f.stem), m["id"]) not in EXCLUDED]
        songs.append({"id": int(f.stem), "title": j["file_metadata"]["title"], "artist": j["file_metadata"]["artist"],
                      "times": times, "dur": durs, "labels": [labels[i] for i in keep], "meta": [meta[i] for i in keep]})
    return songs


def category(a: C.Chord, b: C.Chord) -> str:
    """Kind of disagreement between two labels on the same beat."""
    if a.label == b.label:
        return "identical"
    if not a.is_chord or not b.is_chord:
        return "N/X vs chord" if (a.is_chord != b.is_chord) else "N vs X"
    if a.pcs == b.pcs:
        return "same set, different root/bass" if (a.root != b.root) else ("inversion only" if a.bass != b.bass else "notation only")
    if a.root == b.root:
        fa, fb = C.family(a), C.family(b)
        if fa == fb:
            if a.pcs < b.pcs or b.pcs < a.pcs:
                return "same root+family, one adds tones (e.g. C vs Cmaj7)"
            return "same root+family, different added tones"
        if {fa, fb} <= {"maj", "min"}:
            return "same root, major vs minor"
        if "power" in (fa, fb) or "single" in (fa, fb):
            return "same root, power/unison vs full chord"
        if "sus" in (fa, fb):
            return "same root, sus vs triad"
        return "same root, other quality change"
    jac = len(a.pcs & b.pcs) / len(a.pcs | b.pcs)
    if a.pcs < b.pcs or b.pcs < a.pcs:
        return "different root, one set contains the other (e.g. Am vs C6, pedal)"
    if jac >= 0.5:
        return "different root, strong overlap (Jaccard >= 0.5)"
    if jac > 0:
        return "different root, weak overlap"
    return "unrelated (no common pitch class)"


def vector(c: C.Chord, allow_reduced: bool):
    v = C.reference_vector(c)
    if v is not None:
        return v, "supported"
    if allow_reduced:
        r = C.reduced_chord(c)
        if r is not None:
            return C.reference_vector(r), "reduced"
    return None, "unsupported"


def main():
    songs = load()
    out = {"excluded_annotations": {f"{k[0]}:{k[1]}": v for k, v in EXCLUDED.items()},
           "songs": len(songs), "beats": int(sum(len(s["times"]) for s in songs)),
           "minutes": float(sum(s["dur"].sum() for s in songs) / 60)}
    # ---------- A: pairwise agreement (duration-weighted over beats where both are chords, unless stated)
    levels = defaultdict(lambda: [0.0, 0.0])
    def add(name, ok, w):
        levels[name][0] += w * ok; levels[name][1] += w
    cats = Counter(); cat_dur = Counter()
    boundary = []
    for s in songs:
        P = [[C.parse(l) for l in L] for L in s["labels"]]
        for i, j in pairs(s):
            for t, w in enumerate(s["dur"]):
                a, b = P[i][t], P[j][t]
                cat = category(a, b)
                cats[cat] += 1; cat_dur[cat] += w
                add("exact_label_all_beats", a.label == b.label, w)
                add("chord_vs_N_agreement", a.is_chord == b.is_chord, w)
                if a.is_chord and b.is_chord:
                    add("exact_label", a.label == b.label, w)
                    add("pitch_class_set", a.pcs == b.pcs, w)
                    add("root", a.root == b.root, w)
                    add("root_and_family", (a.root, C.family(a)) == (b.root, C.family(b)), w)
                    ra, rb = C.reduced_chord(a), C.reduced_chord(b)
                    if ra is not None and rb is not None:
                        add("reduced_to_frozen_quality", ra.pcs == rb.pcs, w)
                    add("jaccard_mean", len(a.pcs & b.pcs) / len(a.pcs | b.pcs), w)
                    if a.root == b.root and a.pcs == b.pcs:
                        add("bass_given_same_chord", a.bass == b.bass, w)
            # boundaries: beats where the label changes
            ca = {t for t in range(1, len(P[i])) if P[i][t].label != P[i][t - 1].label}
            cb = {t for t in range(1, len(P[j])) if P[j][t].label != P[j][t - 1].label}
            tp = len(ca & cb)
            boundary.append((tp, len(ca), len(cb)))
    out["A_pairwise_agreement"] = {k: v[0] / v[1] for k, v in levels.items()}
    tp, na, nb = (sum(x[k] for x in boundary) for k in range(3))
    out["A_boundary_agreement"] = {"change_beats_matched_F1_exact_beat": 2 * tp / (na + nb)}
    tot = sum(cat_dur.values())
    out["C_disagreement_categories_time_share"] = {k: v / tot for k, v in cat_dur.most_common()}
    dis = {k: v for k, v in cat_dur.items() if k != "identical"}
    out["C_share_among_disagreements"] = {k: v / sum(dis.values()) for k, v in sorted(dis.items(), key=lambda kv: -kv[1])}
    # family pair matrix for disagreements with same root
    fam_pairs = Counter()
    qual_pairs = Counter()
    for s in songs:
        P = [[C.parse(l) for l in L] for L in s["labels"]]
        for i, j in pairs(s):
            for t, w in enumerate(s["dur"]):
                a, b = P[i][t], P[j][t]
                if a.is_chord and b.is_chord and a.label != b.label:
                    qa = C.frozen_quality(a) or a.shorthand or "maj"
                    qb = C.frozen_quality(b) or b.shorthand or "maj"
                    key = " vs ".join(sorted([qa + ("" if a.root == b.root else "@other_root"), qb]))
                    qual_pairs[key] += w
    out["C_top_quality_pairs_time_s"] = dict(qual_pairs.most_common(25))
    # timing: is a disagreement explained by the other expert's label one beat earlier/later?
    shift = Counter(); shift_tot = Counter()
    for s in songs:
        P = [[C.parse(l) for l in L] for L in s["labels"]]
        n = len(s["dur"])
        for i, j in pairs(s):
            for t, w in enumerate(s["dur"]):
                a, b = P[i][t], P[j][t]
                if not (a.is_chord and b.is_chord) or a.pcs == b.pcs:
                    continue
                cat = category(a, b)
                near = any(0 <= t + d < n and (P[j][t + d].pcs == a.pcs or P[i][t + d].pcs == b.pcs) for d in (-1, 1))
                shift[cat] += w * near; shift_tot[cat] += w
    out["C_disagreement_explained_by_one_beat_timing_shift"] = {k: shift[k] / shift_tot[k] for k in sorted(shift_tot, key=lambda k: -shift_tot[k])}
    allw = sum(shift_tot.values())
    out["C_disagreement_explained_by_one_beat_timing_shift_overall"] = sum(shift.values()) / allw
    # ---------- B: empirical distributions, annotator profiles
    prof = defaultdict(lambda: Counter())
    for s in songs:
        for a, (L, m) in enumerate(zip(s["labels"], s["meta"])):
            P = [C.parse(l) for l in L]
            for c, w in zip(P, s["dur"]):
                p = prof[m["id"]]
                p["time"] += w
                if c.is_chord:
                    p["chord_time"] += w
                    p["pcs_x_time"] += len(c.pcs) * w
                    p["seventh_or_ext_time"] += (len(c.pcs) > 3) * w
                    p["inversion_time"] += (c.bass != c.root) * w
                    p["unsupported_time"] += (C.frozen_quality(c) is None) * w
            p["changes"] += sum(1 for t in range(1, len(P)) if P[t].label != P[t - 1].label)
            p["difficulty"] += (m["difficulty"] or 0); p["minutes"] += (m["minutes"] or 0); p["songs"] += 1
    out["B_annotator_profiles"] = {k: {"instrument": None, "mean_pitch_classes": v["pcs_x_time"] / v["chord_time"],
                                       "share_7ths_or_extensions": v["seventh_or_ext_time"] / v["chord_time"],
                                       "share_inversions": v["inversion_time"] / v["chord_time"],
                                       "share_unsupported_quality": v["unsupported_time"] / v["chord_time"],
                                       "share_no_chord": 1 - v["chord_time"] / v["time"],
                                       "changes_per_minute": v["changes"] / (v["time"] / 60),
                                       "mean_reported_difficulty": v["difficulty"] / v["songs"], "mean_minutes": v["minutes"] / v["songs"]}
                                   for k, v in sorted(prof.items())}
    for s in songs:
        for m in s["meta"]:
            out["B_annotator_profiles"][m["id"]]["instrument"] = m["instrument"]
    # distinct interpretations per beat
    nd = Counter(); nd_dur = Counter(); maxshare = []
    for s in songs:
        for t, w in enumerate(s["dur"]):
            labs = [s["labels"][a][t] for a in range(len(s["labels"]))]
            P = [C.parse(l) for l in labs]
            if not all(p.is_chord for p in P):
                continue
            sets = Counter(p.pcs for p in P)
            nd[len(sets)] += 1; nd_dur[len(sets)] += w
            maxshare.append((max(sets.values()) / len(P), w))
    tot = sum(nd_dur.values())
    out["B_distinct_pitch_class_sets_per_beat"] = {str(k): nd_dur[k] / tot for k in sorted(nd_dur)}
    ms = np.array(maxshare)
    bins = {"<=0.34 (no majority)": ms[:, 0] <= 0.34, "0.5": np.isclose(ms[:, 0], 0.5), "0.67-0.75": (ms[:, 0] > 0.6) & (ms[:, 0] < 0.8), "1.0 (all agree)": ms[:, 0] == 1.0}
    out["B_majority_share_distribution"] = {k: float(ms[m, 1].sum() / ms[:, 1].sum()) for k, m in bins.items()}
    # ---------- E: compatibility impact of disagreement
    per_cat = defaultdict(list)
    mix_err = []; any_unsupported = 0; tot_beats = 0
    pc_disagree = []
    for s in songs:
        P = [[C.parse(l) for l in L] for L in s["labels"]]
        for t, w in enumerate(s["dur"]):
            cs = [P[a][t] for a in range(len(P))]
            if not all(c.is_chord for c in cs):
                continue
            tot_beats += 1
            vecs = [vector(c, allow_reduced=False) for c in cs]
            if any(v is None for v, _ in vecs):
                any_unsupported += 1
                continue
            V = np.array([v for v, _ in vecs])
            mix = V.mean(0)
            for i, j in pairs(s):
                d = np.abs(V[i] - V[j])
                per_cat[category(cs[i], cs[j])].append((d.mean(), d.max(), w))
            mix_err.append((np.abs(V - mix).mean(), w))
            pc_disagree.append((np.ptp(V, 0), w))
    out["E_beats_all_four_chords"] = tot_beats
    out["E_beats_all_four_supported"] = tot_beats - any_unsupported
    out["E_compat_difference_by_category"] = {k: {"pairs": len(v), "mean_abs_diff_12pc": float(np.average([x[0] for x in v], weights=[x[2] for x in v])),
                                                  "mean_max_diff": float(np.average([x[1] for x in v], weights=[x[2] for x in v])),
                                                  "share_pairs_mean_diff_lt_0.05": float(np.average([x[0] < 0.05 for x in v], weights=[x[2] for x in v]))}
                                              for k, v in sorted(per_cat.items(), key=lambda kv: -len(kv[1]))}
    me = np.array(mix_err)
    out["E_expert_vs_mixture_mean_abs_diff"] = float(np.average(me[:, 0], weights=me[:, 1]))
    R = np.array([x[0] for x in pc_disagree]); W = np.array([x[1] for x in pc_disagree])
    out["E_share_of_beat_pcs_where_experts_differ_by"] = {f"ge_{th}": float(np.average((R >= th - 1e-9).mean(1), weights=W)) for th in (1/3, 2/3, 1.0)}
    # label-level disagreement that is compatibility-irrelevant
    allp = [(m, mx, w, k) for k, v in per_cat.items() if k != "identical" for (m, mx, w) in v]
    a = np.array([(x[0], x[2]) for x in allp])
    out["E_disagreeing_pairs_compat_diff_lt_0.05"] = float(np.average(a[:, 0] < 0.05, weights=a[:, 1]))
    out["E_disagreeing_pairs_compat_diff_ge_0.2"] = float(np.average(a[:, 0] >= 0.2, weights=a[:, 1]))
    C.dump("casd_ambiguity.json", out)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("C_top")}, indent=1)[:6000])


if __name__ == "__main__":
    main()
