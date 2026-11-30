#!/usr/bin/env python3
"""
Per-recording harmonic features exactly as production computes them (no vocal input to chord selection; the vocal stem
is passed only to the production accompaniment guard, as production does):

  harmony.build_harmonic_context(other, drums, sr, vocals)  -> tuning, corrected CENS, beats
  axis1_chord.beat_segments / segment_mean_chroma          -> beat-segment chroma V (n, 12)
  axis1_chord.segment_state                                -> production weights, status, informativeness Ic

plus per-segment references from ground truth: the chord label with the largest overlap (Harte, inversion from the
ground-truth bass), its purity (overlap share), the ground-truth bass pitch class (largest-duration lowest note) and
its role; and the boundary flag (a reference chord change inside the segment or at a neighbouring edge).

  python features.py suite|p2       -> data/experiment_archives/axis1_bass_aware_inference/features/<source>/<id>__<cond>.pkl
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np

import cb

C, AX = cb.C, cb.AX
import harmony  # noqa: E402

HARTE = {"maj": "maj", "min": "min", "dom7": "7", "maj7": "maj7", "min7": "min7", "dim": "dim", "hdim7": "hdim7",
         "aug": "aug", "sus2": "sus2", "sus4": "sus4", "power": "5"}
DEG = {0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "7"}
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def segment_refs(edges, chords, bass_notes, label_fn):
    n = len(edges) - 1
    labels, purity, bass_pc, bass_role, boundary = [], np.zeros(n), np.full(n, -1), [], np.zeros(n, bool)
    starts = np.array([c["start_s"] for c in chords])
    for i in range(n):
        a, b = edges[i], edges[i + 1]
        ov = np.array([overlap(a, b, c["start_s"], c["end_s"]) for c in chords])
        bo = {}
        for x in bass_notes:
            o = overlap(a, b, x["onset_s"], x["offset_s"])
            if o > 0:
                bo[(x["pc"], x.get("role", ""))] = bo.get((x["pc"], x.get("role", "")), 0) + o
        if bo:
            (bpc, role), _ = max(bo.items(), key=lambda kv: kv[1])
            bass_pc[i] = bpc; bass_role.append(role)
        else:
            bass_role.append("none")
        if not ov.size or ov.max() <= 0:
            labels.append("N"); continue
        k = int(np.argmax(ov))
        purity[i] = ov[k] / max(b - a, 1e-9)
        labels.append(label_fn(chords[k], bass_pc[i]))
        boundary[i] = bool(np.any((starts > a + 0.05) & (starts < b - 0.05)))
    # neighbour edges: a reference change at either edge of the segment
    ch_at = np.array([np.any(np.abs(starts - e) < 0.08) for e in edges])
    edge_change = ch_at[:-1] | ch_at[1:]
    return labels, purity, bass_pc, bass_role, boundary, edge_change


def suite_label(c, bpc):
    root, q = c["root"], c["quality"]
    base = f"{NAMES[root]}:{HARTE[q]}"
    if bpc >= 0 and (bpc - root) % 12 != 0 and (bpc - root) % 12 in [iv for iv in AX.QUALITIES[q]]:
        return base + "/" + DEG[(bpc - root) % 12]
    return base


def p2_label(c, bpc):
    return c["label"]


def items(source):
    root = cb.ARCHIVE / source
    for d in sorted(root.iterdir()):
        if not (d / "ground_truth.json").exists():
            continue
        gt = json.load(open(d / "ground_truth.json"))
        for cond in ("clean", "demucs"):
            yield d, gt, cond


def main():
    import soundfile as sf
    source = sys.argv[1]
    out = cb.ARCHIVE / "features" / source
    out.mkdir(parents=True, exist_ok=True)
    for d, gt, cond in items(source):
        rid = gt.get("cid") or gt["pid"]
        f = out / f"{rid}__{cond}.pkl"
        if f.exists():
            continue
        sub = d if cond == "clean" else d / "demucs"
        st = {k: sf.read(str(sub / f"{k}.wav"), dtype="float32") for k in ("vocals", "other", "drums")}
        sr = st["other"][1]
        ctx = harmony.build_harmonic_context(st["other"][0], st["drums"][0], sr, vocals=st["vocals"][0])
        edges = AX.beat_segments(ctx.frame_times, ctx.beat_times)
        V = AX.segment_mean_chroma(ctx.salience, ctx.frame_times, edges)
        S = AX.segment_state(V)
        labels, purity, bpc, role, boundary, edge_change = segment_refs(
            edges, gt["chords"], gt["bass_notes"], suite_label if source == "suite" else p2_label)
        rec = {"id": rid, "source": source, "cond": cond, "split": gt["split"], "group": gt.get("condition", rid),
               "condition": gt.get("condition", "pop909"), "timbre": gt.get("bass_timbre", gt.get("timbre")),
               "edges": np.asarray(edges), "V": V, "dur": np.diff(edges), "Ic": S.Ic, "prod_status": S.status,
               "prod_W": S.weights, "labels": labels, "purity": purity, "gt_bass_pc": bpc, "gt_bass_role": role,
               "boundary": boundary, "edge_change": edge_change, "tuning_semitones": float(ctx.tuning_semitones),
               "has_accompaniment": bool(ctx.has_accompaniment), "tuning_source": ctx.tuning_source, "accompaniment": ctx.accompaniment,
               "beat_times": np.asarray(ctx.beat_times),
               "gt_chord_durs_beats": [(c["end_s"] - c["start_s"]) / (gt.get("beat_s") or 60.0 / gt["tempo"]) for c in gt["chords"]],
               "gt_chords": gt["chords"]}
        pickle.dump(rec, open(f, "wb"))
        print(rid, cond, len(V), "segments", "acc" if ctx.has_accompaniment else "NO_ACC", round(ctx.tuning_semitones * 100, 1), flush=True)


if __name__ == "__main__":
    main()
