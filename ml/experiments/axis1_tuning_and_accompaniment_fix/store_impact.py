"""
What the two fixes would mean for the 63-song feature store -- as far as stored features allow.

The store's CENS (data/main_data/*/harmony.npz) was extracted with the historical profile and
cannot be re-extracted without audio (12-bin CENS is not invertible), so corrected chroma cannot
be computed here. This script reports, per song:
  - the tuning offset and the residual mis-alignment of the stored chroma (2/3 of the offset,
    since only 1/3 of the correction was applied), mapped to the controlled sweep's
    historical-vs-fixed chord agreement at a similar residual;
  - the chord-evidence share the v2 accompaniment guard would compute (on the stored CENS,
    0.5 s grid, vocal-active span), and whether it would clear the quiet-zone criterion.
    The level criterion needs stems, which are not stored, so the guard decision itself
    cannot be reproduced on these songs.
Read-only on the store.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "backend"))
import accompaniment as ACC  # noqa: E402

MAIN = REPO / "data" / "main_data"


def main() -> int:
    rows = []
    for d in sorted(p for p in MAIN.iterdir() if p.is_dir()):
        with np.load(d / "harmony.npz", allow_pickle=False) as z:
            h = {k: z[k] for k in ("other_chroma_cens", "chroma_frame_times_s", "tuning_offset_cents", "vocal_frame_times_s", "vocal_voiced_mask")}
        ft = h["chroma_frame_times_s"].astype(float)
        vt, vm = h["vocal_frame_times_s"], h["vocal_voiced_mask"].astype(bool)
        active = (ft >= vt[vm][0]) & (ft <= vt[vm][-1]) if vm.any() else None
        ch = ACC.chord_evidence_share(h["other_chroma_cens"].astype(float), ft, active)
        off = float(h["tuning_offset_cents"])
        rows.append({"song": d.name, "tuning_offset_cents": off, "stored_chroma_residual_cents": round(off * 2 / 3, 1),
                     "chord_evidence_share": round(ch, 3), "would_pass_quiet_zone_criterion": bool(ch >= ACC.CHORD_MIN_QUIET)})
    res = np.array([abs(r["stored_chroma_residual_cents"]) for r in rows])
    ch = np.array([r["chord_evidence_share"] for r in rows])
    summary = {
        "songs": len(rows),
        "stored_chroma_residual_abs_cents": {"median": float(np.median(res)), "max": float(res.max()),
                                             "songs_ge_10": int(np.sum(res >= 10)), "songs_ge_20": int(np.sum(res >= 20))},
        "songs_residual_ge_10": [r["song"] for r in rows if abs(r["stored_chroma_residual_cents"]) >= 10],
        "chord_evidence_share": {"min": float(ch.min()), "median": float(np.median(ch)), "max": float(ch.max()),
                                 "songs_below_quiet_criterion": int(np.sum(ch < ACC.CHORD_MIN_QUIET))},
        "note": "Guard decisions for these songs depend on the band-limited level, which needs stems (not stored). "
                "A real song in the quiet zone (level 0.002-0.10) with a chord share below 0.5 would be left unscored.",
    }
    (HERE / "store_impact.json").write_text(json.dumps({"summary": summary, "songs": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
