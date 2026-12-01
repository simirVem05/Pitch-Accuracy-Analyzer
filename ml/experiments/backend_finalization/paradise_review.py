#!/usr/bin/env python3
"""
Paradise listening-review list (diagnostic; nothing is tuned on it).

From the final end-to-end run (data/real_audio_validation/<song>_final/), using the production modules:
  1. beat runs where the bass changes the root of the top interpretation (same chroma, bass reliability forced
     to 0 vs the real bass): candidates for the pedal-bass concern
  2. the notes whose harmonic fit moved most between chord_v1 (the 2026-11-29 consolidated run) and chord_v2
-> ml/experiments/backend_finalization/results/paradise_review.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "backend"))
import axis1_chord as AX  # noqa: E402
import bass as BS  # noqa: E402
import chord_hmm as CH  # noqa: E402
from chord_evidence import beat_segments, segment_mean_chroma  # noqa: E402
from chord_vocabulary import INTERP_NAMES, PC_NAMES, ROOT  # noqa: E402

FINAL = REPO / "data/real_audio_validation/Sade - Paradise - Official - 1988_final"
OLD = REPO / "data/real_audio_validation/paradise_consolidated"


def runs(mask, edges):
    out, s = [], None
    for j, m in enumerate(list(mask) + [False]):
        if m and s is None:
            s = j
        if not m and s is not None:
            out.append((s, j))
            s = None
    return [(float(edges[a]), float(edges[b])) for a, b in out]


def main():
    import soundfile as sf
    import harmony
    st = {k: sf.read(str(FINAL / "stems" / f"{k}.wav"), dtype="float32") for k in ("vocals", "other", "drums", "bass")}
    sr = st["other"][1]
    ctx = harmony.build_harmonic_context(st["other"][0], st["drums"][0], sr, vocals=st["vocals"][0])
    edges = beat_segments(ctx.frame_times, ctx.beat_times)
    v = segment_mean_chroma(ctx.salience, ctx.frame_times, edges)
    tr = BS.extract_bass_track(st["bass"][0], sr, ctx.tuning_semitones)
    b, q = BS.aggregate_longest(tr, edges)
    silent = AX.silent_segments(ctx.accompaniment_band_energy, ctx.frame_times, edges)
    with_bass = CH.infer(v, b, q, silent=silent)
    no_bass = CH.infer(v, b, np.zeros_like(q), silent=silent)
    ok = ~with_bass.abstained
    top_b = np.where(ok, np.argmax(np.nan_to_num(with_bass.weights), 1), -1)
    top_n = np.where(ok, np.argmax(np.nan_to_num(no_bass.weights), 1), -1)
    root_changed = ok & (ROOT[top_b] != ROOT[top_n])
    seg = np.diff(edges)
    changes = []
    for a, e in runs(root_changed, edges):
        js = [j for j in range(len(seg)) if edges[j] >= a - 1e-9 and edges[j + 1] <= e + 1e-9]
        changes.append({"start_s": round(a, 2), "end_s": round(e, 2), "beats": len(js),
                        "with_bass": sorted({INTERP_NAMES[top_b[j]] for j in js}), "without_bass": sorted({INTERP_NAMES[top_n[j]] for j in js}),
                        "bass_pitch_classes": sorted({PC_NAMES[int(np.argmax(b[j]))] for j in js if q[j] > 0}),
                        "mean_bass_reliability": round(float(np.mean(q[js])), 3)})
    old = {n["id"]: n for n in json.load(open(OLD / "notes.json"))}
    new = {n["id"]: n for n in json.load(open(FINAL / "notes.json"))}
    moved = []
    for i, n in new.items():
        a, c = old[i]["axis1"]["harmonic_fit"], n["axis1"]["harmonic_fit"]
        if a is None or c is None:
            continue
        moved.append({"id": i, "start_s": round(n["start_s"], 2), "end_s": round(n["end_s"], 2), "pitch": n["pitch_name"],
                      "chord_v1": round(a, 3), "chord_v2": round(c, 3), "delta": round(c - a, 3),
                      "chord_v1_dominant": (old[i]["axis1"].get("dominant_chord") or {}).get("chord"),
                      "chord_v2_dominant": (n["axis1"].get("dominant_chord") or {}).get("chord")})
    moved.sort(key=lambda r: -abs(r["delta"]))
    d = np.array([r["delta"] for r in moved])
    out = {"beats_scored": int(ok.sum()), "beats_root_changed_by_bass": int(root_changed.sum()),
           "time_share_root_changed_by_bass": float(seg[root_changed].sum() / seg[ok].sum()),
           "root_change_runs": changes,
           "notes_compared": len(moved), "notes_moved_gt_0.1": int(np.sum(np.abs(d) > 0.1)),
           "notes_moved_full_tier": int(np.sum(np.abs(d) >= 1 / 3 - 1e-9)), "mean_abs_delta": float(np.mean(np.abs(d))),
           "largest_moves": moved[:25]}
    p = Path(__file__).resolve().parent / "results" / "paradise_review.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("root_change_runs", "largest_moves")}, indent=1))
    for c in changes[:15]:
        print(c)
    for m in moved[:10]:
        print(m)


if __name__ == "__main__":
    main()
