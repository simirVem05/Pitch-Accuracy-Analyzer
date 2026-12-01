"""
Optional natural-language report (Gemini). Built ONLY from numeric fields and fixed status
codes of the analysis result, through format specs -- never from a filename or any other
user-supplied string -- so the prompt-injection surface is closed by construction.

The report degrades gracefully: a missing key or any SDK failure returns an explanatory
string rather than raising, and does not expose the SDK's error text.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

GEMINI_MODEL = "gemini-2.5-flash"


def _num(x: Optional[float], fmt: str, missing: str = "not measured") -> str:
    return missing if x is None else format(x, fmt)


def _axis1_section(a1: Dict[str, Any]) -> str:
    if a1.get("harmonic_fit_index") is None:
        return """1. HARMONIC FIT - NOT MEASURED. There was no trustworthy harmonic reference (no accompaniment,
   only separation residue, or uninformative chroma). Say plainly that note choice could not be
   assessed and that this says nothing about how well the notes were chosen. Do not guess at it."""
    band = a1.get("rule_uncertainty_band") or [None, None]
    cov = (a1.get("harmonic_reference_coverage") or {}).get("song_time_share_scored_segments")
    root_w = a1.get("mean_dominant_root_weight")
    bass = a1.get("bass_evidence") or {}
    return f"""1. HARMONIC FIT (index {a1['harmonic_fit_index']:.2f} on a 0-1 ordinal scale; NOT a percentage) - whether the
   chosen notes are compatible with the chords estimated from the instrumental and bass at the moment they
   were sung. Each note is placed in a music-theory tier (1 chord tone, 0.67 stable extension, 0.33 tension,
   0 clash) and tiers are averaged by duration. Rule-uncertainty range {_num(band[0], '.2f')}-{_num(band[1], '.2f')};
   with melodic context (passing/neighbour tones) {_num(a1.get('context_adjusted_index'), '.2f')}.
   Harmonic reference available for {_num(cov, '.0%')} of the song. Average relative weight of the estimated
   chord root {_num(root_w, '.2f')} (a plausibility weight, not a probability; values well below 1 mean the chord
   reading is uncertain). Bass reliably detected on {_num(bass.get('scored_segment_time_share_reliable'), '.0%')}
   of scored beats. The scale is theory-derived and not validated against listeners. A low tier is not by
   itself a mistake: tensions and chromatic notes can be deliberate. If the chord reading is uncertain, say
   the harmonic reading is tentative."""


def _axis2_section(a2: Dict[str, Any]) -> str:
    if a2.get("mean_absolute_predicted_deviation_cents") is None:
        return """2. INTONATION - NOT MEASURED (no scorable notes)."""
    raw = a2.get("raw_target_deviation") or {}
    tuning_note = ("against the instrumental's own tuning" if a2.get("tuning_source") == "accompaniment"
                   else "against standard A440 pitch, because no trustworthy instrumental tuning was available")
    return f"""2. INTONATION - how far each note's pitch center sat from where a reference-quality rendition would
   place it, as estimated by a trained model that accounts for normal expressive contour (scoops,
   vibrato). Mean estimated deviation {a2['mean_absolute_predicted_deviation_cents']:.1f} cents (median
   {_num(a2.get('median_absolute_predicted_deviation_cents'), '.1f')}). For reference, the model reports about
   {a2['model_reference']['validation_clean_note_mae_cents']:.0f} cents on unmodified professional recordings, so values
   near that are at the model's floor. A provisional index is {_num(a2.get('intonation_index'), '.2f')} (0-1, NOT a
   percentage, not listener-validated). Separately, the plain distance from the equal-tempered target, measured
   {tuning_note}, has a median of {_num(raw.get('median_abs_cents'), '.1f')} cents; that is a different
   measurement and must not be presented as the same thing as the model estimate."""


def build_report_prompt(result: Dict[str, Any]) -> str:
    a1, a2, ad = result["axis1"], dict(result["axis2"]), result["audio_diagnostics"]
    a2["tuning_source"] = ad.get("tuning_source")
    return f"""
You are a supportive vocal coach. Write a concise, constructive report (6-10 sentences) for a singer.

The analysis measured two INDEPENDENT things. Discuss them separately and never average or combine them:

{_axis1_section(a1)}
{_axis2_section(a2)}

Context:
- Notes analyzed: {ad['notes_detected']}
- Confidently tracked vocal: {_num(ad.get('voiced_coverage'), '.0%')} of the track
- Detected tempo: {_num(ad.get('tempo_bpm'), '.0f', 'unknown')} BPM

Requirements:
- Address the axes separately, then briefly say what their combination suggests.
- Distinguish insufficient evidence from poor performance.
- Give practical advice: note centers, phrasing, breath support, ear training.
- Do NOT claim the singer made mistakes only because some notes scored low on harmonic fit.
- Do NOT comment on vibrato quality, emotional expression or tone; they were not measured.
- If tracked vocal coverage is below about 70%, note that parts of the vocal could not be confidently
  analyzed, which happens with layered harmonies or heavy production.
""".strip()


def generate_report(result: Dict[str, Any]) -> str:
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Report could not be generated: missing GEMINI_API_KEY in environment."
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        response = genai.GenerativeModel(GEMINI_MODEL).generate_content(build_report_prompt(result))
        return (response.text or "").strip() or "Report generated, but the response was empty."
    except Exception:
        log.exception("Gemini report generation failed")
        return "Report unavailable: the report service could not be reached."
