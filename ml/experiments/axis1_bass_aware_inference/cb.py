"""
Shared setup for the bass-aware chord-inference research (2026-11-30). Research only.
Reuses the previous investigation's modules read-only (ml/experiments/axis1_chord_inference_research/).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PREV = REPO / "ml" / "experiments" / "axis1_chord_inference_research"
sys.path[:0] = [str(PREV), str(REPO / "backend"), str(REPO / "scripts")]
import common as C  # noqa: E402  (previous investigation: parser, vocabulary, paths)

AX = C.AX
ARCHIVE = REPO / "data" / "experiment_archives" / "axis1_bass_aware_inference"
RESULTS = HERE / "results"
PREV_ARCHIVE = C.ARCHIVE
QUALS = list(AX.QUALITIES)


def dump(name, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=1, allow_nan=False,
                            default=lambda o: o.item() if hasattr(o, "item") else (list(o) if isinstance(o, tuple) else str(o))))
    return p


def category(bass_pc: int, root: int, pcs) -> str:
    """Relation of a bass pitch class to a chord: root / third / fifth / seventh / other_tone / non_chord."""
    if bass_pc == root:
        return "root"
    if bass_pc not in pcs:
        return "non_chord"
    iv = (bass_pc - root) % 12
    return {3: "third", 4: "third", 7: "fifth", 6: "fifth", 8: "fifth", 10: "seventh", 11: "seventh", 2: "other_tone", 5: "other_tone"}.get(iv, "other_tone")
