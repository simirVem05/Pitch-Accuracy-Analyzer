from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv

from axis1_chord import METHOD_ID as CHORD_V1, score_chord_v1_from_context
from harmony import HARMONIC_PROFILES, PROFILE_HISTORICAL, PROFILE_V2, apply_local_reference, build_harmonic_context, score_key_compliance
from note_segmentation import segment_notes
from preprocess import detect_pitch
from scoring import build_graph_points, score_intonation
from separation import separate

# Axis 1 scoring methods. "legacy" is the production default and the only method
# whose output the frontend reads. "chord_v1" is EXPERIMENTAL and opt-in: it keeps
# every legacy field unchanged and adds `axis1_method` plus an `axis1_chord_v1`
# block alongside (see axis1_chord.py and ml/experiments/axis1_backend_integration/).
AXIS1_LEGACY = "legacy"
AXIS1_METHODS = (AXIS1_LEGACY, CHORD_V1)


def harmonic_reference_metrics(context, local_mask: Optional[List[bool]] = None) -> Dict[str, Any]:
    """
    v2-profile diagnostics on the harmonic reference: whether the accompaniment was trusted
    (and why), where the tuning offset came from, and which chroma processing was used.
    Additive to the legacy metrics; numbers only.
    """
    acc = context.accompaniment or {}
    est = context.tuning_estimate_semitones
    return {
        "profile": context.profile,
        "chroma_version": context.chroma_version,
        "accompaniment_status": acc.get("status"),
        "accompaniment_trusted": bool(context.has_accompaniment),
        "accompaniment_reason": acc.get("reason"),
        "level_ratio_band": acc.get("level_ratio_band"),
        "chord_evidence_share": acc.get("chord_evidence_share"),
        "local_low_level_share": acc.get("local_low_level_share"),
        "tuning_source": context.tuning_source,
        "tuning_estimate_cents": None if est is None else float(est * 100.0),
        "tuning_used_cents": float(context.tuning_cents),
        "notes_without_local_reference": None if local_mask is None else int(sum(1 for x in local_mask if not x)),
    }


def validate_axis1_method(method: str) -> str:
    if method not in AXIS1_METHODS:
        raise ValueError(f"Unknown axis1_method '{method}'. Supported: {', '.join(AXIS1_METHODS)}")
    return method


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    return x


def _duration_weighted_mean(values: List[float], weights: List[float]) -> float:
    if not values:
        return 0.0
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    total = float(np.sum(w))
    if total <= 0:
        return float(np.mean(v))
    return float(np.sum(v * w) / total)


def compute_metrics(
    segments: List[Dict[str, Any]],
    voiced_coverage: float,
    tuning_cents: float,
    tempo_bpm: float,
) -> Dict[str, Any]:
    """
    Aggregate both axes, weighted by note duration so a grace note does not count
    as much as a sustained one.
    """
    scored_for_key = [s for s in segments if s.get("key_compliance") is not None]

    key_values = [float(s["key_compliance"]) for s in scored_for_key]
    key_weights = [float(s["duration_s"]) for s in scored_for_key]

    int_values = [float(s["intonation_score"]) for s in segments]
    int_weights = [float(s["duration_s"]) for s in segments]

    deviations = np.asarray([float(s["abs_cents_deviation"]) for s in segments], dtype=float)

    return {
        "key_compliance": _duration_weighted_mean(key_values, key_weights) if scored_for_key else None,
        "intonation_accuracy": _duration_weighted_mean(int_values, int_weights),
        "median_cents_deviation": float(np.median(deviations)) if deviations.size else 0.0,
        "total_notes_analyzed": int(len(segments)),
        "notes_scored_for_key": int(len(scored_for_key)),
        "voiced_coverage": float(voiced_coverage),
        "tuning_offset_cents": float(tuning_cents),
        "tempo_bpm": float(tempo_bpm),
        "has_accompaniment": bool(scored_for_key),
    }


def build_gemini_prompt(metrics: Dict[str, Any]) -> str:
    if metrics["key_compliance"] is None:
        key_section = """1. KEY COMPLIANCE - NOT MEASURED. No instrumental was found in this upload, so there was
   no harmonic reference to compare the sung notes against. Say plainly that note choice could
   not be assessed and that uploading the full song (instrumental plus vocals) would enable it.
   Do not guess at it or infer it from the intonation figure."""
    else:
        key_section = f"""1. KEY COMPLIANCE ({metrics['key_compliance']:.1%}) - whether the notes they chose fit the song's
   own harmony. Derived by comparing each sung note against the pitch-class content of the
   separated instrumental at that moment, allowing about one beat of slack for notes sung
   slightly before or after a chord change. A low value can mean adventurous or borderline note
   choices, not necessarily mistakes."""

    return f"""
You are a supportive vocal coach. Write a concise, constructive report (6-10 sentences) for a singer.

The analysis measured two INDEPENDENT things. Discuss them separately and never average them:

{key_section}
2. INTONATION ACCURACY ({metrics['intonation_accuracy']:.1%}) - whether those notes were sung
   cleanly. Median absolute deviation was {metrics['median_cents_deviation']:.1f} cents, measured
   against a target corrected for this song's tuning offset of {metrics['tuning_offset_cents']:+.1f} cents.

Context:
- Notes analyzed: {metrics['total_notes_analyzed']} (of which {metrics['notes_scored_for_key']} had usable harmonic context)
- Confidently scorable vocal: {metrics['voiced_coverage']:.0%} of the track
- Detected tempo: {metrics['tempo_bpm']:.0f} BPM

Requirements:
- Address the axes separately, then briefly explain what their combination suggests.
  Strong intonation with weaker key compliance suggests confident execution of adventurous
  choices; the reverse suggests safe choices needing tighter pitch control.
- Give practical advice: note centers, phrasing, breath support, ear training.
- Do NOT claim the singer is overall sharp or flat - only unsigned deviations were measured.
- Do NOT comment on vibrato or portamento; they were not measured.
- If coverage is below about 70%, note that parts of the vocal could not be confidently
  analyzed, which happens with layered harmonies or heavy production.
""".strip()


def _chord_v1_prompt_section(chord: Dict[str, Any]) -> str:
    """Numbers-only description of the experimental index; never interpolates user strings."""
    summ = chord["summary"]
    idx = summ.get("harmonic_compatibility_index")
    if idx is None:
        return """3. EXPERIMENTAL CHORD-BASED INDEX - NOT MEASURED for this upload (no usable harmonic
   reference). Do not mention it further."""
    return f"""3. EXPERIMENTAL CHORD-BASED INDEX ({idx:.2f} on a 0-1 ordinal scale; NOT a percentage) - a provisional
   second reading of note choice. Each note is placed in a music-theory tier relative to the chord estimated
   from the instrumental (1 = chord tone, 0.67 = stable extension, 0.33 = tension, 0 = clash) and the tiers are
   averaged by duration. {summ['notes_scored']} of {summ['notes_total']} notes were scored. It has not been
   validated against listeners. Mention it at most in one sentence as an experimental cross-check of item 1;
   do not present it as a grade, do not convert it to a percentage, and never combine it with intonation."""


def build_report_prompt(metrics: Dict[str, Any]) -> str:
    """Legacy prompt unchanged; in chord_v1 mode an experimental section is inserted before the context."""
    prompt = build_gemini_prompt(metrics)
    ref = metrics.get("harmonic_reference")
    if ref is not None and metrics["key_compliance"] is None and ref.get("accompaniment_status") == "RESIDUE_ONLY":
        prompt = prompt.replace(
            "No instrumental was found in this upload, so there was\n   no harmonic reference",
            "Any instrumental in this upload was too faint to separate reliably from the vocal, so there was\n   no trustworthy harmonic reference", 1)
    if ref is not None and ref.get("tuning_source") != "accompaniment":
        prompt = prompt.replace(
            "against a target corrected for this song's tuning offset of",
            "against standard A440 pitch (no instrumental tuning reference was available; offset", 1).replace(
            "cents.\n\nContext:", "cents).\n\nContext:", 1)
    chord = metrics.get("axis1_chord_v1")
    if chord is not None:
        prompt = prompt.replace("\n\nContext:\n", "\n" + _chord_v1_prompt_section(chord) + "\n\nContext:\n", 1)
    return prompt


def generate_report(metrics: Dict[str, Any]) -> str:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Report could not be generated: missing GEMINI_API_KEY in environment."

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(build_report_prompt(metrics))
        return (response.text or "").strip() or "Report generated, but the response was empty."
    except Exception as e:
        return f"Report unavailable ({type(e).__name__}: {e})"


def run_backend(
    audio_path: str,
    *,
    with_report: bool = True,
    axis1_method: str = AXIS1_LEGACY,
    axis1_debug: bool = False,
    harmonic_profile: str = PROFILE_V2,
) -> Tuple[List[Tuple[float, Optional[float]]], Dict[str, Any], str]:
    """
    Full-mix analysis. Returns (graph_points, metrics, report).

    axis1_method="legacy" (default) returns exactly the production metrics.
    axis1_method="chord_v1" additionally returns the experimental chord-based
    Axis 1 under metrics["axis1_chord_v1"]; legacy fields are computed identically.

    harmonic_profile="v2" (default) uses the corrected chroma tuning units and the
    multi-property accompaniment guard, and adds metrics["harmonic_reference"].
    harmonic_profile="v1_historical" reproduces the pre-fix pipeline exactly (same metrics
    keys and values as before the fix), e.g. for comparison with the stored feature store.

    The two axes are independent measurements sharing two prerequisites: stem
    separation and note segmentation. Both prerequisites are sequential and
    dominate runtime, so the axes are separate functions for testability rather
    than for concurrency.
    """
    validate_axis1_method(axis1_method)
    if harmonic_profile not in HARMONIC_PROFILES:
        raise ValueError(f"Unknown harmonic_profile '{harmonic_profile}'. Supported: {', '.join(HARMONIC_PROFILES)}")
    stems = separate(audio_path)

    context = build_harmonic_context(
        stems.other, stems.percussive, stems.sample_rate, vocals=stems.vocals, profile=harmonic_profile
    )

    track = detect_pitch(stems.vocals, stems.sample_rate)

    segments = segment_notes(track.time, track.frequency, context.tuning_semitones)
    if not segments:
        raise ValueError(
            "No sung notes were detected. The vocal may be absent, too quiet, or "
            "too heavily processed to track."
        )

    segments = score_key_compliance(segments, context)
    local_mask = apply_local_reference(segments, context) if harmonic_profile == PROFILE_V2 else None
    segments = score_intonation(segments)

    graph_points = build_graph_points(segments)
    metrics = compute_metrics(
        segments,
        voiced_coverage=track.coverage,
        tuning_cents=context.tuning_cents,
        tempo_bpm=context.tempo_bpm,
    )
    if harmonic_profile != PROFILE_HISTORICAL:
        metrics["harmonic_reference"] = harmonic_reference_metrics(context, local_mask)
    if axis1_method == CHORD_V1:
        # Reads the accompaniment context and the segments' pitch class and timing
        # only; does not mutate segments, so Axis 2 and the graph are untouched.
        metrics["axis1_method"] = CHORD_V1
        metrics["axis1_chord_v1"] = score_chord_v1_from_context(segments, context, include_debug=axis1_debug,
                                                                note_reference_mask=local_mask)
    report = generate_report(metrics) if with_report else ""

    return graph_points, metrics, report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze a full mixed song.",
        epilog="Example: python main.py sample_songs/dont.mp3",
    )
    parser.add_argument("audio_path")
    parser.add_argument("--no-report", action="store_true", help="skip the Gemini report")
    parser.add_argument("--axis1-method", choices=AXIS1_METHODS, default=AXIS1_LEGACY,
                        help="Axis 1 method; chord_v1 is experimental and adds fields without changing legacy ones")
    parser.add_argument("--axis1-debug", action="store_true", help="chord_v1 only: include per-note chord hypotheses")
    parser.add_argument("--harmonic-profile", choices=HARMONIC_PROFILES, default=PROFILE_V2,
                        help="v2 (default): fixed chroma tuning units + accompaniment guard; v1_historical: pre-fix pipeline")
    args = parser.parse_args(argv)

    graph_points, metrics, report = run_backend(
        args.audio_path, with_report=not args.no_report,
        axis1_method=args.axis1_method, axis1_debug=args.axis1_debug, harmonic_profile=args.harmonic_profile,
    )

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(_to_jsonable(metrics), indent=4), encoding="utf-8")
    (out_dir / "graph_points.json").write_text(json.dumps(_to_jsonable(graph_points), indent=4), encoding="utf-8")
    if report:
        (out_dir / "report.txt").write_text(report, encoding="utf-8")

    key = metrics["key_compliance"]
    print("ANALYSIS COMPLETE")
    print(f"  Key compliance      {key:.1%}" if key is not None else "  Key compliance      n/a (no instrumental found)")
    print(f"  Intonation accuracy {metrics['intonation_accuracy']:.1%}")
    print(f"  Coverage            {metrics['voiced_coverage']:.0%}")
    print(f"  Notes               {metrics['total_notes_analyzed']} ({metrics['notes_scored_for_key']} with harmony)")
    print(f"  Tuning offset       {metrics['tuning_offset_cents']:+.1f} cents")
    print(f"  Tempo               {metrics['tempo_bpm']:.0f} BPM")
    chord = metrics.get("axis1_chord_v1")
    if chord is not None:
        idx = chord["summary"]["harmonic_compatibility_index"]
        print("  [experimental] chord_v1 index " + (f"{idx:.3f} (0-1 ordinal, not a percentage)" if idx is not None else "n/a")
              + f", {chord['summary']['notes_scored']}/{chord['summary']['notes_total']} notes scored")
    print(f"  -> {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
