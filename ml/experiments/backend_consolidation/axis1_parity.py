#!/usr/bin/env python3
"""
Axis 1 parity: the consolidated backend/axis1_chord.py against the pre-consolidation version
(git revision REF, default 6f15b546) on identical inputs -- every stored song's saved CENS
chroma, beats, tempo and tuning from harmony.npz, and its canonical notes, with and without a
local-reference mask. Every summary and per-note field must be identical except the two
intentional additions/edits: per-note `dominant_chord` (new) and the `interpretation` text.

  python ml/experiments/backend_consolidation/axis1_parity.py [--ref 6f15b546]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "backend"))
import axis1_chord as NEW  # noqa: E402
from note_segmentation import segment_notes  # noqa: E402

MAIN = REPO / "data" / "main_data"
IGNORED = {"dominant_chord", "interpretation"}


def load_ref(ref: str):
    src = subprocess.run(["git", "show", f"{ref}:backend/axis1_chord.py"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    path = Path(tempfile.mkdtemp()) / "axis1_chord_ref.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("axis1_chord_ref", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["axis1_chord_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


def diff(a, b, path=""):
    """List of paths where a and b differ (exact equality; NaN == NaN)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in set(a) | set(b):
            if k in IGNORED:
                continue
            if k not in a or k not in b:
                out.append(f"{path}.{k} (missing)")
            else:
                out += diff(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path} (length)"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
        return out
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return []
    return [] if a == b else [path]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="6f15b546")
    args = ap.parse_args()
    REF = load_ref(args.ref)
    songs = sorted(p.name for p in MAIN.iterdir() if (p / "harmony.npz").exists())
    rows = []
    for song in songs:
        with np.load(MAIN / song / "harmony.npz", allow_pickle=False) as h:
            H = {k: np.asarray(h[k]) for k in h.files}
        notes = segment_notes(H["vocal_frame_times_s"], H["vocal_f0_hz"], float(H["tuning_offset_semitones"]),
                              confidence=H["vocal_crepe_confidence"])
        rng = np.random.default_rng(len(notes))
        mask = list(rng.random(len(notes)) > 0.1)      # exercise the local-reference abstention path
        for label, m in (("no_mask", None), ("mask", mask)):
            kw = dict(tempo_bpm=float(H["estimated_tempo_bpm"]), tuning_cents=float(H["tuning_offset_cents"]),
                      has_accompaniment=True, include_debug=True, chroma_version="stored", note_reference_mask=m)
            a = NEW.score_chord_v1(notes, H["other_chroma_cens"], H["chroma_frame_times_s"], H["beat_times_s"], **kw)
            b = REF.score_chord_v1(notes, H["other_chroma_cens"], H["chroma_frame_times_s"], H["beat_times_s"], **kw)
            d = diff(a, b)
            rows.append({"song": song, "case": label, "notes": len(notes), "differences": d[:10], "n_differences": len(d),
                         "index_new": a["summary"]["harmonic_compatibility_index"], "index_ref": b["summary"]["harmonic_compatibility_index"]})
    out = {"reference_revision": args.ref, "songs": len(songs), "cases": len(rows),
           "all_identical": all(r["n_differences"] == 0 for r in rows),
           "ignored_fields": sorted(IGNORED), "per_case": rows}
    (Path(__file__).parent / "axis1_parity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_case"}, indent=1))
    return 0 if out["all_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
