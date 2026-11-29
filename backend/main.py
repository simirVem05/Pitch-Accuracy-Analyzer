"""
The canonical analysis pipeline, its response schema, and the CLI.

  audio -> Demucs stems (separation.py)
        -> accompaniment tuning, tuning-corrected CENS chroma of `other`, trust decision, beats (harmony.py)
        -> CREPE f0 of the vocal stem (preprocess.py)
        -> canonical note segmentation, targets on the accompaniment's tuning (note_segmentation.py)
        -> per-note local harmonic reference (harmony.local_reference_mask)
        -> Axis 1: chord estimation from the accompaniment chroma + tier compatibility (axis1_chord.py)
        -> Axis 2: frozen V3 model on each note's own contour (axis2_features.py, axis2_model.py)
        -> two independently aggregated axes + diagnostics (+ optional report, reporting.py)

Demucs and CREPE run once; both axes read the same notes. The axes are never averaged or
combined: a deliberate tension sung dead-center is low on Axis 1 and excellent on Axis 2, and
any single number would describe neither.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

import axis1_chord as AX
from axis2_model import Axis2Model, load_model, score_notes
from harmony import HarmonicContext, build_harmonic_context, local_reference_mask
from note_segmentation import segment_notes
from preprocess import PitchTrack, detect_pitch
from reporting import generate_report
from separation import Stems, separate

SCHEMA_VERSION = "2.0"

# The chart lifts the pen across a rest longer than this instead of drawing through it.
SILENCE_BREAK_S = 0.1

ACCOMPANIMENT_LIMITATIONS = (
    "Heuristic guard: thresholds come from 14 synthetic recordings (plus variants) and the 63-song "
    "chord-share distribution, not from a validated decision rule. An accompaniment that only doubles "
    "the melody passes; a quiet, sparse real accompaniment may be left unscored; if the separator puts "
    "the whole voice into `other`, it is accepted as PRESENT."
)


def json_safe(x: Any) -> Any:
    """numpy -> Python, NaN/inf -> None, recursively. The API never emits NaN or Infinity."""
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return json_safe(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


def _wmean(v: np.ndarray, w: np.ndarray) -> Optional[float]:
    ok = np.isfinite(v) & np.isfinite(w)
    return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if ok.any() and np.sum(w[ok]) > 0 else None


def _timeline(notes: Sequence[Dict], values: Sequence[Optional[float]]) -> List[List[Optional[float]]]:
    """[time, value] at each note's start and end; [t, None] across rests so the chart breaks."""
    pts: List[List[Optional[float]]] = []
    for i, (n, v) in enumerate(zip(notes, values)):
        if i > 0 and n["start"] - notes[i - 1]["end"] > SILENCE_BREAK_S:
            pts.append([max(n["start"] - 1e-3, notes[i - 1]["end"]), None])
        pts.append([n["start"], v])
        if n["end"] > n["start"]:
            pts.append([n["end"], v])
    return pts


def _axis1_block(a1: Dict[str, Any], notes: Sequence[Dict]) -> Dict[str, Any]:
    s = a1["summary"]
    H = np.array([np.nan if x["harmonic_compatibility"] is None else x["harmonic_compatibility"] for x in a1["notes"]])
    span = np.array([n["duration_s"] for n in notes])
    voiced = np.array([n["voiced_duration_s"] for n in notes])
    return {
        "method": AX.METHOD_ID,
        "method_version": AX.METHOD_VERSION,
        "status": s["status"],
        "unscored_reason": s.get("unscored_reason"),
        "harmonic_fit_index": s["harmonic_compatibility_index"],
        "context_adjusted_index": s.get("context_adjusted_index"),
        "rule_uncertainty_band": s.get("rule_band_index"),
        "chord_identity_uncertainty": {
            "mean_spread": s.get("mean_chord_identity_spread"),
            "note_time_share_spread_ge_1_3": s.get("note_time_share_identity_spread_ge_1_3"),
        },
        "evidence_distribution": {
            "note_time_share_by_status": s.get("note_time_share_by_status"),
            "song_time_share_by_status": s.get("song_time_share_by_status"),
        },
        "tier_distribution": s.get("score_distribution"),
        "notes_total": s["notes_total"],
        "notes_scored": s["notes_scored"],
        "notes_without_local_reference": s.get("notes_without_local_reference"),
        "scored_note_coverage": s["scored_note_time_share"],
        "context_rules": s.get("context_rules"),
        "notes_context_lifted": s.get("notes_context_lifted"),
        # The index weights notes by span (first to last voiced frame), as validated. This
        # reports how much it would move if weighted by voiced time instead (diagnostic only).
        "weighting_check": {
            "index_note_span_weighted": s["harmonic_compatibility_index"],
            "index_voiced_duration_weighted": _wmean(H, voiced),
            "scored_note_span_s": float(span[np.isfinite(H)].sum()),
            "scored_voiced_s": float(voiced[np.isfinite(H)].sum()),
        },
        "interpretation": s["interpretation"],
    }


def _audio_diagnostics(ctx: HarmonicContext, track: PitchTrack, notes: Sequence[Dict], a1: Dict[str, Any],
                       local_mask: Sequence[bool]) -> Dict[str, Any]:
    acc = ctx.accompaniment or {}
    st = np.array([n["start"] for n in notes])
    en = np.array([n["end"] for n in notes])
    beats = None
    if ctx.frame_times.size:
        beats = AX.beat_diagnostics(ctx.frame_times, ctx.beat_times, ctx.tempo_bpm,
                                    AX.beat_segments(ctx.frame_times, ctx.beat_times), st, en)
    return {
        "voiced_coverage": track.coverage,
        "tempo_bpm": ctx.tempo_bpm if ctx.tempo_bpm > 0 else None,
        "tuning_offset_cents": ctx.tuning_cents,
        "tuning_estimate_cents": ctx.tuning_estimate_semitones * 100.0,
        "tuning_source": ctx.tuning_source,
        "chroma_version": ctx.chroma_version,
        "accompaniment": {
            "status": acc.get("status"),
            "trusted": bool(ctx.has_accompaniment),
            "reason": acc.get("reason"),
            "level_ratio_band": acc.get("level_ratio_band"),
            "chord_evidence_share": acc.get("chord_evidence_share"),
            "local_low_level_share": acc.get("local_low_level_share"),
            "thresholds": acc.get("thresholds"),
            "limitations": ACCOMPANIMENT_LIMITATIONS,
        },
        "beats": beats,
        "tuning_grid": a1.get("diagnostics", {}).get("tuning"),
        "notes_detected": len(notes),
        "notes_without_local_harmonic_reference": int(sum(1 for m in local_mask if not m)),
        "note_span_total_s": float(sum(n["duration_s"] for n in notes)),
        "voiced_note_total_s": float(sum(n["voiced_duration_s"] for n in notes)),
    }


def analyze_stems(stems: Stems, model: Axis2Model, *, include_diagnostics: bool = False) -> Dict[str, Any]:
    """Everything after separation. Returns the JSON-safe response without the report."""
    ctx = build_harmonic_context(stems.other, stems.percussive, stems.sample_rate, vocals=stems.vocals)
    track = detect_pitch(stems.vocals, stems.sample_rate)
    notes = segment_notes(track.time, track.frequency, ctx.tuning_semitones, confidence=track.confidence)
    if not notes:
        raise ValueError("No sung notes were detected. The vocal may be absent, too quiet, or too heavily processed to track.")

    local_mask, local_level = local_reference_mask(notes, ctx)
    a1 = AX.score_chord_v1(
        notes, ctx.salience, ctx.frame_times, ctx.beat_times,
        tempo_bpm=ctx.tempo_bpm, tuning_cents=ctx.tuning_cents, has_accompaniment=ctx.has_accompaniment,
        reference_reason=(ctx.accompaniment or {}).get("reason"), chroma_version=ctx.chroma_version,
        include_debug=include_diagnostics, note_reference_mask=local_mask,
    )
    a2 = score_notes(notes, model, tuning_source=ctx.tuning_source, include_debug=include_diagnostics)

    a1_notes = {x["index"]: x for x in a1["notes"]}
    out_notes = []
    for i, n in enumerate(notes):
        x, y = a1_notes[i], a2["notes"][i]
        out_notes.append({
            "id": n["note_id"],
            "start_s": n["start"], "end_s": n["end"],
            "duration_s": n["duration_s"], "voiced_duration_s": n["voiced_duration_s"], "n_voiced_frames": n["n_voiced_frames"],
            "target_midi": n["target_note"], "pitch_name": n["note_name"], "pitch_class": n["pitch_class"],
            "raw_core_deviation_cents": n["core_median_cents"], "raw_median_deviation_cents": n["median_cents"],
            "axis1": {
                "scored": x["scored"], "harmonic_fit": x["harmonic_compatibility"], "evidence_status": x["evidence_status"],
                "reason_code": x["reason_code"], "rule_band": x["rule_band"], "chord_identity_spread": x["chord_identity_spread"],
                "context_rule": (x["context"] or {}).get("rule"), "context_adjusted": (x["context"] or {}).get("adjusted"),
                "dominant_chord": x.get("dominant_chord"), "beat_extrapolated_share": x["beat_extrapolated_share"],
                "local_harmonic_reference": bool(local_mask[i]), "local_accompaniment_level": local_level[i],
            },
            "axis2": y,
        })

    axis2 = dict(a2["summary"])
    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "axis1": _axis1_block(a1, notes),
        "axis2": axis2,
        "audio_diagnostics": _audio_diagnostics(ctx, track, notes, a1, local_mask),
        "notes": out_notes,
        "visualizations": {
            "intonation_timeline": _timeline(notes, [y["predicted_abs_deviation_cents"] for y in a2["notes"]]),
            "harmonic_fit_timeline": _timeline(notes, [a1_notes[i]["harmonic_compatibility"] for i in range(len(notes))]),
            "units": {"intonation_timeline": "predicted |deviation| in cents (lower is closer)",
                      "harmonic_fit_timeline": "expected tier, 0-1 ordinal (not a percentage)"},
        },
        "report": None,
    }
    if include_diagnostics:
        result["diagnostics"] = {
            "axis1_config": a1["config"],
            "axis1_segments": a1.get("diagnostics", {}).get("segments"),
            "axis1_note_hypotheses": [x.get("debug") for x in sorted(a1["notes"], key=lambda r: r["index"])],
            "chord_timeline": AX.chord_timeline(ctx.salience, ctx.frame_times, ctx.beat_times),
            "axis2": a2.get("debug"),
        }
    return json_safe(result)


def run_analysis(audio_path: str, *, with_report: bool = True, include_diagnostics: bool = False,
                 model: Optional[Axis2Model] = None) -> Dict[str, Any]:
    """
    Full analysis of one uploaded recording. The Axis 2 model is loaded (and hash-verified)
    BEFORE separation so a missing model fails in seconds rather than after minutes of Demucs.
    Raises ValueError for user-facing conditions and axis2_model.Axis2ModelUnavailable when the
    frozen model cannot be loaded.
    """
    model = model or load_model()
    stems = separate(audio_path)
    result = analyze_stems(stems, model, include_diagnostics=include_diagnostics)
    if with_report:
        result["report"] = generate_report(result)
    json.dumps(result, allow_nan=False)        # contract: valid JSON, no NaN/Infinity
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze a full mixed song on two independent axes.",
                                     epilog="Example: python main.py song.mp3 --no-report")
    parser.add_argument("audio_path")
    parser.add_argument("--no-report", action="store_true", help="skip the Gemini report (no network call)")
    parser.add_argument("--diagnostics", action="store_true", help="include chord hypotheses, chord timeline and Axis 2 features")
    parser.add_argument("--out", default="outputs", help="output directory (default: outputs/)")
    args = parser.parse_args(argv)

    r = run_analysis(args.audio_path, with_report=not args.no_report, include_diagnostics=args.diagnostics)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(r, indent=1, allow_nan=False), encoding="utf-8")
    if r.get("report"):
        (out / "report.txt").write_text(r["report"], encoding="utf-8")

    a1, a2, ad = r["axis1"], r["axis2"], r["audio_diagnostics"]
    f = lambda x, d=3: "n/a" if x is None else f"{x:.{d}f}"  # noqa: E731
    print("ANALYSIS COMPLETE")
    print(f"  Axis 1 harmonic fit      {f(a1['harmonic_fit_index'])} (0-1 ordinal; context-adjusted {f(a1['context_adjusted_index'])}; "
          f"{a1['notes_scored']}/{a1['notes_total']} notes; {a1['status']})")
    print(f"  Axis 2 predicted |dev|   mean {f(a2['mean_absolute_predicted_deviation_cents'], 1)} c, median "
          f"{f(a2['median_absolute_predicted_deviation_cents'], 1)} c; provisional index {f(a2['intonation_index'])}")
    print(f"  Coverage                 {ad['voiced_coverage']:.0%} voiced; {ad['notes_detected']} notes")
    print(f"  Tuning                   {ad['tuning_offset_cents']:+.1f} c ({ad['tuning_source']}); accompaniment {ad['accompaniment']['status']}")
    print(f"  -> {out}/result.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
