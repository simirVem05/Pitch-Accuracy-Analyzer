"""
Controlled tuning sweep: chroma alignment, chord recognition and compatibility vs global offset,
historical (v1) vs fixed (v2) chroma processing.

Material: the generated accompaniment and vocal of two synthetic cases (01_major: triads with a
chord-tone melody; 03_extensions: seventh chords with 9/11/13 melody notes), re-rendered with
every instrument and the voice offset by -49 ... +49 cents. The harmonic context is built by
production `harmony.build_harmonic_context` (profile v1_historical / v2). To isolate the chroma,
notes are the *generated* notes (no CREPE), labelled the way production segmentation would label
them: pitch class = round(true MIDI + (offset - estimated tuning)/100).

If the tuning estimate wraps near +-50 c, chroma and vocal labels move by the same semitone; the
sweep reports that shift and evaluates chords and the oracle in the shifted frame.

Outputs tuning_sweep.json and a printed table. Clean stems only (no Demucs).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "backend"), str(REPO / "scripts")]

import axis1_chord as AX  # noqa: E402
import harmony  # noqa: E402
import run_synthetic_axis1_validation as R  # noqa: E402
import synthetic_axis1_audio as S  # noqa: E402

OFFSETS = (-49, -45, -40, -30, -20, -10, 0, 10, 20, 30, 40, 45, 49)
CASES = ("01_major", "03_extensions")


def nonchord_mass(sal, ft, chords):
    """Mean normalized chroma mass outside the sounding chord's pitch classes (lower = better aligned)."""
    vals = []
    for ch in chords:
        mk = (ft >= ch["start_s"] + 0.2) & (ft < ch["end_s"] - 0.2)
        if mk.sum() < 5:
            continue
        m = sal[:, mk].mean(axis=1)
        m = m / max(m.max(), 1e-12)
        vals.append(float(np.sum(np.delete(m, ch["pitch_classes"])) / (12 - len(ch["pitch_classes"]))))
    return float(np.mean(vals))


def evaluate(case_id: str, cents: float) -> dict:
    base = R.case_by_id()[case_id]
    c = S.Case(**{**base.__dict__, "tuning_cents": float(cents), "case_id": f"{case_id}_{cents:+.0f}"})
    r = S.render(c)
    gt = R.annotate(r.ground_truth)
    out = {"case": case_id, "offset_cents": cents}
    for profile in ("v1_historical", "v2"):
        ctx = harmony.build_harmonic_context(r.stems["other"], r.stems["drums"], S.SR, vocals=r.stems["vocals"], profile=profile)
        est = ctx.tuning_semitones * 100.0 if ctx.tuning_source == "accompaniment" else (ctx.tuning_estimate_semitones or 0.0) * 100.0
        shift = int(np.round((cents - ctx.tuning_semitones * 100.0) / 100.0))     # label shift production would apply
        g = R.shifted_gt(gt, shift) if shift else gt
        sal = ctx.salience
        ft = ctx.frame_times
        cev = R.chord_eval(g, {"frame_times": ft, "salience": sal}, ctx.beat_times)
        segs = [{"start": n["start_s"], "end": n["end_s"], "target_note": n["midi"] + shift, "pitch_class": (n["midi"] + shift) % 12,
                 "duration_s": n["duration_s"], "core_median_cents": 0.0} for n in gt["vocal_notes"]]
        sc = AX.score_chord_v1(segs, sal, ft, ctx.beat_times, has_accompaniment=ctx.has_accompaniment)
        H = np.array([np.nan if x["harmonic_compatibility"] is None else x["harmonic_compatibility"] for x in sorted(sc["notes"], key=lambda x: x["index"])])
        O = np.array([R.oracle_vec(g["chords"], s["start"], s["end"])[s["pitch_class"]] for s in segs])
        ok = np.isfinite(H)
        out[profile] = {
            "tuning_estimate_cents": round(float(est), 1), "tuning_used_cents": round(ctx.tuning_cents, 1), "label_shift_semitones": shift,
            "accompaniment_status": (ctx.accompaniment or {}).get("status"),
            "nonchord_mass": round(nonchord_mass(sal, ft, g["chords"]), 4),
            "chord_root": cev["root_accuracy"], "chord_exact": cev["exact_set_agreement"], "chord_jaccard": cev["jaccard"],
            "status_CHORD": cev["status_time_share"]["CHORD"],
            "compat_mae_vs_oracle": float(np.mean(np.abs(H[ok] - O[ok]))) if ok.any() else None,
            "index": sc["summary"]["harmonic_compatibility_index"],
            "oracle_index": float(np.sum(O * [s["duration_s"] for s in segs]) / np.sum([s["duration_s"] for s in segs])),
        }
    return out


def main() -> int:
    rows = [evaluate(cid, c) for cid in CASES for c in OFFSETS]
    (HERE / "tuning_sweep.json").write_text(json.dumps(rows, indent=1))
    print("case           offset | est   shift | nonchord v1 -> v2 | exact v1 -> v2 | root v1 -> v2 | MAE v1 -> v2 | index v1 / v2 / oracle")
    for r in rows:
        a, b = r["v1_historical"], r["v2"]
        print(f"{r['case']:14s} {r['offset_cents']:+4.0f} | {b['tuning_estimate_cents']:+5.0f} {b['label_shift_semitones']:+d}     | "
              f"{a['nonchord_mass']:.3f} -> {b['nonchord_mass']:.3f}     | {a['chord_exact']:.3f} -> {b['chord_exact']:.3f}  | "
              f"{a['chord_root']:.3f} -> {b['chord_root']:.3f} | {a['compat_mae_vs_oracle']:.3f} -> {b['compat_mae_vs_oracle']:.3f} | "
              f"{a['index']:.3f} / {b['index']:.3f} / {b['oracle_index']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
