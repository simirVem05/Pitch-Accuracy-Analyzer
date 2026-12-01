#!/usr/bin/env python3
"""
Build backend/axis1_transitions.json, the frozen chord-transition artifact, from the research reference
(research_reference.py -> transitions.npz, computed with the pre-migration research code on Billboard dev),
and verify that the production loader reconstructs the research switch matrix bit for bit.

  python ml/experiments/backend_finalization/build_axis1_transitions.py           # write + verify
  python ml/experiments/backend_finalization/build_axis1_transitions.py --verify  # verify only
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "backend"))
import chord_hmm as CH  # noqa: E402
from chord_vocabulary import QUALITY_NAMES  # noqa: E402

REF = REPO / "data/experiment_archives/backend_finalization/research_reference/transitions.npz"


def build():
    z = np.load(REF)
    assert list(z["quals"]) == QUALITY_NAMES
    counts = z["counts"].astype(int).tolist()
    art = {
        "artifact": "axis1_transitions",
        "version": CH.TRANSITIONS_VERSION,
        "description": "Rotation-invariant chord-change counts N[quality_from, root interval, quality_to] over "
                       "consecutive beat-level reference interpretations whose interpretation changes. Self-"
                       "transitions are NOT counted (the HMM's self-transition probability is a separate constant).",
        "quality_order": QUALITY_NAMES,
        "interval_order": list(range(12)),
        "interval_definition": "(root_to - root_from) mod 12, semitones",
        "counts": counts,
        "counts_are_smoothed": False,
        "smoothing": 1.0,
        "construction": "S[i, j] = (N[q_i, (r_j - r_i) % 12, q_j] + smoothing) for j != i, S[i, i] = 0, rows normalized "
                        "to sum 1 (chord_hmm.switch_matrix; research bassinf.interp_transitions)",
        "source": {
            "dataset": "McGill Billboard (Chordino NNLS features + annotations), beat-level references",
            "split": "Billboard dev (504 entries; groups disjoint from the held-out and CASD-overlap entries)",
            "n_entries": int(z["n_songs"]),
            "label_mapping": "Harte labels -> one of the 11 frozen qualities (chord-inference research common.frozen_quality); "
                             "unsupported labels and no-chord break the sequence",
            "research_code": "ml/experiments/axis1_bass_aware_inference/exp.py fit_transitions (revision dcdc67e8)",
            "frozen_configuration": "ml/experiments/axis1_bass_aware_inference/results/frozen_audio.json compat_mse.F_pyin",
        },
        "reproduction": "git worktree add /tmp/pam_premigration dcdc67e8; ln -s \"$PWD/data\" /tmp/pam_premigration/data; "
                        "python ml/experiments/backend_finalization/research_reference.py --premigration /tmp/pam_premigration; "
                        "python ml/experiments/backend_finalization/build_axis1_transitions.py",
        "n_changes": int(np.sum(counts)),
    }
    art["counts_sha256"] = CH._counts_digest(art["quality_order"], art["counts"], art["smoothing"])
    CH.TRANSITIONS_PATH.write_text(json.dumps(art, indent=1) + "\n")
    print("wrote", CH.TRANSITIONS_PATH, "n_changes", art["n_changes"], "sha", art["counts_sha256"][:16])


def verify():
    CH.load_transitions.cache_clear()
    A = CH.load_transitions()
    R = np.load(REF)["A"]
    d = float(np.max(np.abs(A - R)))
    print("max |A_production - A_research| =", d, "bitwise equal:", bool(np.array_equal(A, R)))
    return d


if __name__ == "__main__":
    if "--verify" not in sys.argv:
        build()
    raise SystemExit(0 if verify() == 0.0 else 1)
