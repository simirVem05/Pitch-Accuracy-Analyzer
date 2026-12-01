# Verbatim copy of ml/experiments/backend_consolidation/segmentation_parity.py (2026-11-29), re-run after the
# backend finalization; only the output path differs so the historical record is not overwritten.
#!/usr/bin/env python3
"""
Canonical segmentation parity: re-derive every song's notes from data/main_data/<song>/harmony.npz
with backend/note_segmentation.segment_notes and compare, array for array, with the stored
schema-2 notes.npz (built by the former note_segmentation_v2 CANONICAL_CONFIG).

  python ml/experiments/backend_consolidation/segmentation_parity.py

Read-only: never writes data/main_data. Writes segmentation_parity.json next to this script.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "backend"))
from note_segmentation import segment_notes  # noqa: E402

MAIN = REPO / "data" / "main_data"
SCALAR = {"target_midi_note": "target_note", "start_time_s": "start", "end_time_s": "end", "duration_s": "duration_s",
          "median_cents_deviation": "median_cents", "core_median_cents_deviation": "core_median_cents",
          "voiced_frame_count": "n_voiced_frames", "pitch_class": "pitch_class"}
CONTOUR = {"contour_source_frame_index": "frame_indices", "contour_time_s": "frame_times", "contour_f0_hz": "f0_hz",
           "contour_cents_deviation": "cents", "contour_crepe_confidence": "confidence"}


def main() -> int:
    manifest = json.loads((MAIN / "manifest.json").read_text())
    songs = sorted(manifest["songs"]) if isinstance(manifest.get("songs"), dict) else sorted(
        p.name for p in MAIN.iterdir() if (p / "notes.npz").exists())
    rows, worst = [], 0.0
    for song in songs:
        with np.load(MAIN / song / "harmony.npz", allow_pickle=False) as h:
            t, f0, conf = (np.asarray(h[k], np.float64) for k in ("vocal_frame_times_s", "vocal_f0_hz", "vocal_crepe_confidence"))
            tuning = float(h["tuning_offset_semitones"])
        notes = segment_notes(t, f0, tuning, confidence=conf)
        with np.load(MAIN / song / "notes.npz", allow_pickle=False) as z:
            ref = {k: np.asarray(z[k]) for k in z.files}
        ok = len(notes) == ref["note_index"].size
        max_diff = 0.0
        exact = True
        if ok:
            for rk, nk in SCALAR.items():
                a = np.asarray([n[nk] for n in notes], dtype=np.float64)
                b = ref[rk].astype(np.float64)
                d = float(np.max(np.abs(a - b))) if a.size else 0.0
                max_diff = max(max_diff, d)
                exact &= bool(np.array_equal(a, b))
            for rk, nk in CONTOUR.items():
                a = np.concatenate([np.asarray(n[nk], np.float64) for n in notes]) if notes else np.zeros(0)
                b = ref[rk].astype(np.float64)
                if a.shape != b.shape:
                    ok = False
                    break
                d = float(np.max(np.abs(a - b))) if a.size else 0.0
                max_diff = max(max_diff, d)
                exact &= bool(np.array_equal(a, b))
            offs = np.concatenate([[0], np.cumsum([n["n_voiced_frames"] for n in notes])])
            ok &= bool(np.array_equal(offs, ref["contour_offsets"]))
        worst = max(worst, max_diff)
        rows.append({"song": song, "notes": len(notes), "stored_notes": int(ref["note_index"].size), "match": bool(ok),
                     "bitwise_identical": bool(ok and exact), "max_abs_diff": max_diff})
    out = {"songs": len(rows), "all_match": all(r["match"] for r in rows),
           "all_bitwise_identical": all(r["bitwise_identical"] for r in rows),
           "total_notes": sum(r["notes"] for r in rows), "max_abs_diff_any_field": worst, "per_song": rows}
    (Path(__file__).parent / "results" / "segmentation_parity_rerun.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_song"}, indent=1))
    return 0 if out["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
