#!/usr/bin/env python3
"""
How does the bass relate to the annotated chord? (descriptive; section 6)
  POP909 (symbolic; 300 pieces, deterministic sample): lowest sounding accompaniment pitch at 1/8-beat steps vs the
         CHORDS-track chord (observed bass) and vs the CHORDS-track bass (annotated bass)
  GuitarSet (comp): lowest sounding string per 1/8 beat vs the performed chord; annotated performed bass (/x)
  Billboard: annotated inversions (labels); NNLS bass-chroma maximum vs the annotated chord (observed, frame level)
  CASD: annotated inversions per annotator
Writes results/bass_annotation_analysis.json, including P(bass interval | quality) tables.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import numpy as np

import cb

C = cb.C
sys.dont_write_bytecode = True
sys.path.insert(0, str(cb.REPO / "ml/experiments/axis1_pop909_compatibility"))


def shares(cnt):
    t = sum(cnt.values())
    return {k: v / t for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])} if t else {}


def interval_table(rows):
    """rows: (quality, interval, weight) -> {quality: [12 probs]}"""
    T = defaultdict(lambda: np.zeros(12))
    for q, iv, w in rows:
        T[q][iv] += w
    return {q: (v / v.sum()).round(4).tolist() for q, v in T.items() if v.sum() > 0}


def pop909():
    import pop909_extract as X
    import pop909_io as IO
    X.REL = C.POP909
    man = json.load(open(C.ARCHIVE / "pop909/manifest.json"))
    pids = sorted(man, key=lambda p: C.stable_hash01("bass:" + p))[:300]
    cat, cat_onset, cat_later, cat_short, cat_long, cat_down, cat_off = (Counter() for _ in range(7))
    by_q = defaultdict(Counter)
    ann_inv = Counter()
    rows, rows_ann = [], []
    pedal_t, pedal_blocks, total_t = 0.0, 0, 0.0
    passing, nonchord_runs = 0, 0
    for pid in pids:
        P = X.load_piece(pid)
        m = IO.read_midi(C.POP909 / f"{pid}.mid")
        tr = {t.name: t for t in m.tracks}
        notes = tr["PIANO"].notes + tr["BRIDGE"].notes
        B = IO.POP909_BEAT_TICKS
        end = max(b["end"] for b in P["blocks"])
        steps = 8
        grid = (np.arange(int(end * steps)) + 0.5) / steps
        lo = np.full(grid.size, 999)
        for on, off, p, v in notes:
            i0, i1 = np.searchsorted(grid, on / B), np.searchsorted(grid, off / B)
            lo[i0:i1] = np.minimum(lo[i0:i1], p)
        prev_block_bass = None
        for b in P["blocks"]:
            if len(b["pcs"]) < 3 or b["q"] is None:
                continue
            m_ = (grid >= b["start"]) & (grid < b["end"])
            seq = lo[m_]
            if seq.size == 0:
                continue
            q, r = b["q"], b["root"]
            ann_inv["inversion" if b["bass"] != r else "root_position"] += b["end"] - b["start"]
            rows_ann.append((q, (b["bass"] - r) % 12, b["end"] - b["start"]))
            # runs of the lowest pitch
            runs = []
            for p in seq:
                if runs and runs[-1][0] == p:
                    runs[-1][1] += 1
                else:
                    runs.append([p, 1])
            for k, (p, n) in enumerate(runs):
                d = n / steps
                total_t += d
                if p >= 999:
                    cat["none"] += d; continue
                c = cb.category(p % 12, r, b["pcs"])
                cat[c] += d; by_q[q][c] += d
                rows.append((q, (p % 12 - r) % 12, d))
                (cat_onset if k == 0 else cat_later)[c] += d
                (cat_short if d <= 0.5 else cat_long)[c] += d
                if c == "non_chord":
                    nonchord_runs += 1
                    if d <= 0.5 and 0 < k < len(runs) - 1:
                        passing += 1
            # metric position of the block onset
            first = seq[0] % 12 if seq[0] < 999 else None
            if first is not None:
                db, strong, _ = X.metric_position(int(round(b["start"] * B)), P["tsigs"], P["ppq"])
                (cat_down if db else cat_off)[cb.category(first, r, b["pcs"])] += 1
            # pedal: the block's dominant lowest pc equals the previous block's while the chord differs
            dom = Counter(int(p % 12) for p in seq if p < 999).most_common(1)
            if dom:
                if prev_block_bass is not None and prev_block_bass[0] == dom[0][0] and prev_block_bass[1] != b["pcs"]:
                    pedal_t += b["end"] - b["start"]; pedal_blocks += 1
                prev_block_bass = (dom[0][0], b["pcs"])
    return {"pieces": len(pids), "observed_lowest_note_share": shares(cat),
            "observed_by_quality": {q: shares(c) for q, c in by_q.items()},
            "first_bass_note_of_chord": shares(cat_onset), "later_bass_notes": shares(cat_later),
            "short_bass_notes_le_half_beat": shares(cat_short), "long_bass_notes": shares(cat_long),
            "chord_onset_bass_on_downbeat": shares(cat_down), "chord_onset_bass_off_downbeat": shares(cat_off),
            "annotated_inversion_share": shares(ann_inv),
            "pedal_share_of_chord_time": pedal_t / max(total_t, 1e-9), "pedal_blocks": pedal_blocks,
            "non_chord_bass_runs": nonchord_runs, "of_which_passing_le_half_beat_between_notes": passing / max(nonchord_runs, 1),
            "P_observed_bass_interval_given_quality": interval_table(rows),
            "P_annotated_bass_interval_given_quality": interval_table(rows_ann)}


def guitarset():
    man = json.load(open(C.ARCHIVE / "guitarset/manifest.json"))
    cat, by_style, ann = Counter(), defaultdict(Counter), Counter()
    rows = []
    for name, m in man.items():
        z = np.load(C.ARCHIVE / f"guitarset/{name}.npz")
        for i, lab in enumerate(z["ref_performed|beat"]):
            c = C.parse(lab)
            if not c.is_chord or len(c.pcs) < 2:
                continue
            b = z["symbass|beat"][i]
            d = float(np.diff(z["edges|beat"])[i])
            ann["inversion" if c.bass != c.root else "root_position"] += d
            if b.sum() <= 0:
                cat["none"] += d; continue
            for pc in np.flatnonzero(b > 0):
                w = d * b[pc] / b.sum()
                k = cb.category(int(pc), c.root, c.pcs)
                cat[k] += w; by_style[m["progression"][:-1]][k] += w
                q = C.frozen_quality(c)
                if q:
                    rows.append((q, (int(pc) - c.root) % 12, w))
    return {"observed_lowest_string_share": shares(cat), "by_style": {s: shares(c) for s, c in by_style.items()},
            "annotated_performed_inversion_share": shares(ann), "P_observed_bass_interval_given_quality": interval_table(rows)}


def billboard():
    man = json.load(open(C.ARCHIVE / "billboard/manifest.json"))["songs"]
    seen, ids = set(), []
    for k, m in sorted(man.items(), key=lambda kv: int(kv[0])):
        if m["group"] not in seen:
            seen.add(m["group"]); ids.append(int(k))
    ann, by_q_ann = Counter(), defaultdict(Counter)
    obs, obs_on, obs_later = Counter(), Counter(), Counter()
    rows_ann, rows_obs = [], []
    for sid in ids:
        z = np.load(C.ARCHIVE / f"billboard/{sid:04d}.npz")
        t, Bc = z["frame_t"].astype(float), z["bass"].astype(float)
        for a, b_, lab in zip(z["lab_start"], z["lab_end"], z["lab_label"]):
            c = C.parse(str(lab))
            if not c.is_chord:
                continue
            d = b_ - a
            q = C.frozen_quality(c) or "other"
            inv = c.bass != c.root
            ann["inversion" if inv else "root_position"] += d
            by_q_ann[q]["inversion" if inv else "root_position"] += d
            if C.frozen_quality(c):
                rows_ann.append((q, (c.bass - c.root) % 12, d))
            m = (t >= a) & (t < b_)
            if m.sum() < 3:
                continue
            fr = Bc[m]
            e = fr.sum(1)
            if e.mean() <= 1e-6:
                obs["silent"] += d; continue
            pcs_frame = fr.argmax(1)
            k0 = max(1, int(0.25 * len(pcs_frame)))
            for j, pc in enumerate(pcs_frame):
                cat = cb.category(int(pc), c.root, c.pcs)
                w = d / len(pcs_frame)
                obs[cat] += w
                (obs_on if j < k0 else obs_later)[cat] += w
                if C.frozen_quality(c):
                    rows_obs.append((q, (int(pc) - c.root) % 12, w))
    return {"songs": len(ids), "annotated_inversion_share": shares(ann),
            "annotated_inversion_by_quality": {q: shares(v) for q, v in by_q_ann.items()},
            "nnls_bass_argmax_share": shares(obs), "nnls_first_quarter_of_chord": shares(obs_on), "nnls_later": shares(obs_later),
            "P_annotated_bass_interval_given_quality": interval_table(rows_ann),
            "P_nnls_bass_argmax_interval_given_quality": interval_table(rows_obs)}


def main():
    out = {"pop909_symbolic": pop909(), "guitarset": guitarset(), "billboard": billboard()}
    casd = json.load(open(C.RESULTS / "casd_ambiguity.json"))["B_annotator_profiles"]
    out["casd_annotated_inversion_share_by_annotator"] = {k: v["share_inversions"] for k, v in casd.items()}
    cb.dump("bass_annotation_analysis.json", out)
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, json.dumps({kk: vv for kk, vv in v.items() if not kk.startswith("P_") and kk != "observed_by_quality"}, default=str)[:1500])


if __name__ == "__main__":
    main()
