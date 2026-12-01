"""
Harmonic reference from the separated accompaniment: tuning, chroma, beats, and whether the
accompaniment can be trusted at all. Chord inference lives in chord_hmm.py and scoring in
axis1_chord.py; this module only measures.

Accompaniment signal. Chroma is computed from the Demucs `other` stem alone, never
other + bass: bass measures 2.8-4.6x louder than `other` in real mixes, so summing the
waveforms lets root notes dominate the chromagram and obscure the chord quality (measured:
margin over the best wrong key +0.043 -> +0.014). The bass stem is used as a SEPARATE
observation of the chord (pYIN pitch class per beat, bass.py -> chord_hmm.py), never summed into
the chroma.

Tuning units. librosa.estimate_tuning returns semitones (fractions of a 12-per-octave bin),
while chroma_cens reads `tuning` in fractions of ITS CQT bin (bins_per_octave = 36). The
offset is therefore converted with tuning_semitones_to_cqt_bins; passing the semitone value
straight through (the historical code) applied only 1/3 of the correction to the chroma while
segmentation and Axis 2 applied all of it (ml/experiments/axis1_tuning_and_accompaniment_fix/).

Trust. accompaniment.assess_accompaniment decides whether `other` holds a real accompaniment
or only separation residue of the voice. When it is not trusted, Axis 1 abstains and the
tuning falls back to A440 (TUNING_FALLBACK_SEMITONES), reported as `tuning_source`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np

from accompaniment import LEVEL_ABSENT, assess_accompaniment, band_energies, note_local_levels


CHROMA_SR = 22050
CHROMA_HOP = 512
CHROMA_BINS_PER_OCTAVE = 36          # librosa chroma_cens default, passed explicitly
CHROMA_VERSION = "cens_v2_tuning_in_cqt_bins"

# Without a trustworthy accompaniment there is no instrument grid to align to; an estimate
# from separation residue is noise (an a cappella produced -44 c). A440 is the conventional
# absolute reference, so Axis 2 then measures against standard pitch, and says so.
TUNING_FALLBACK_SEMITONES = 0.0
TUNING_SOURCE_ACCOMPANIMENT = "accompaniment"
TUNING_SOURCE_FALLBACK = "fallback_a440_no_trusted_accompaniment"


def tuning_semitones_to_cqt_bins(tuning_semitones: float, bins_per_octave: int = CHROMA_BINS_PER_OCTAVE) -> float:
    """Convert a tuning offset in semitones (12-TET bins) to fractions of a CQT bin with `bins_per_octave`."""
    return float(tuning_semitones) * float(bins_per_octave) / 12.0


@dataclass(frozen=True)
class HarmonicContext:
    """Tuning-aligned CENS chroma of the accompaniment, beats, and the trust decision."""

    salience: np.ndarray            # (12, n_frames) CENS chroma of `other`
    frame_times: np.ndarray         # (n_frames,)
    hop_s: float
    tuning_semitones: float         # offset USED (after any fallback), fractional semitones from A440
    tuning_source: str              # TUNING_SOURCE_ACCOMPANIMENT | TUNING_SOURCE_FALLBACK
    tuning_estimate_semitones: float  # raw estimate from `other`, before any fallback
    beat_times: np.ndarray          # (n_beats,), may be empty
    tempo_bpm: float
    has_accompaniment: bool         # accompaniment trusted as a harmonic reference
    accompaniment: Dict             # accompaniment.AccompanimentAssessment.as_dict()
    accompaniment_band_energy: Optional[np.ndarray] = None   # per chroma frame, 60-4000 Hz
    vocal_band_energy: Optional[np.ndarray] = None
    chroma_version: str = CHROMA_VERSION

    @property
    def tuning_cents(self) -> float:
        return float(self.tuning_semitones * 100.0)


def estimate_tuning_semitones(y: np.ndarray, sr: int) -> float:
    """
    Fractional-semitone offset of the accompaniment from the A440 grid. Estimated from the
    instrumental rather than the voice: fixed-pitch instruments define the grid the singer
    is aiming at. It feeds both axes (chroma alignment and the note targets).
    """
    if y.size == 0:
        return 0.0
    tuning = librosa.estimate_tuning(y=y, sr=sr)
    return float(tuning) if np.isfinite(tuning) else 0.0


def _track_beats(y: np.ndarray, sr: int) -> Tuple[np.ndarray, float]:
    if y.size < sr:
        return np.zeros(0, dtype=float), 0.0
    try:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    except Exception:
        return np.zeros(0, dtype=float), 0.0
    tempo = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 0.0
    return np.asarray(beats, dtype=float), tempo


def _resample(y: np.ndarray, sample_rate: int) -> np.ndarray:
    out = librosa.resample(y, orig_sr=sample_rate, target_sr=CHROMA_SR) if sample_rate != CHROMA_SR else y
    return np.ascontiguousarray(out, dtype=np.float32)


def _cens(y: np.ndarray, tuning_semitones: float) -> np.ndarray:
    return np.asarray(
        librosa.feature.chroma_cens(
            y=y, sr=CHROMA_SR, hop_length=CHROMA_HOP, bins_per_octave=CHROMA_BINS_PER_OCTAVE,
            tuning=tuning_semitones_to_cqt_bins(tuning_semitones, CHROMA_BINS_PER_OCTAVE),
        ),
        dtype=float,
    )


def build_harmonic_context(
    other: np.ndarray,
    percussive: np.ndarray,
    sample_rate: int,
    vocals: Optional[np.ndarray] = None,
) -> HarmonicContext:
    """
    Tuning estimate, tuning-corrected CENS chroma of `other`, accompaniment trust decision,
    and beats (tracked on the drums stem, or on `other` if there is no drums stem).
    """
    y = _resample(other, sample_rate)
    tuning_est = estimate_tuning_semitones(y, CHROMA_SR)
    salience = _cens(y, tuning_est)
    frame_times = librosa.frames_to_time(np.arange(salience.shape[1]), sr=CHROMA_SR, hop_length=CHROMA_HOP)
    hop_s = float(CHROMA_HOP) / float(CHROMA_SR)

    v22 = _resample(vocals, sample_rate) if vocals is not None and vocals.size else None
    assessment = assess_accompaniment(y, v22, CHROMA_SR, salience, frame_times)
    acc_e, voc_e = band_energies(y, v22, CHROMA_SR) if v22 is not None else (None, None)
    if assessment.trusted:
        tuning, tuning_source = tuning_est, TUNING_SOURCE_ACCOMPANIMENT
    else:
        tuning, tuning_source = TUNING_FALLBACK_SEMITONES, TUNING_SOURCE_FALLBACK
        salience = _cens(y, tuning)          # never scored, but keep chroma consistent with the reported tuning

    beat_source = percussive if percussive.size else other
    beat_times, tempo = _track_beats(_resample(beat_source, sample_rate), CHROMA_SR)

    return HarmonicContext(
        salience=salience,
        frame_times=frame_times,
        hop_s=hop_s,
        tuning_semitones=tuning,
        tuning_source=tuning_source,
        tuning_estimate_semitones=tuning_est,
        beat_times=beat_times,
        tempo_bpm=tempo,
        has_accompaniment=bool(assessment.trusted),
        accompaniment=assessment.as_dict(),
        accompaniment_band_energy=acc_e,
        vocal_band_energy=voc_e,
    )


def local_reference_mask(notes: List[Dict], ctx: HarmonicContext) -> Tuple[List[bool], List[Optional[float]]]:
    """
    Per note: does the accompaniment reach accompaniment.LEVEL_ABSENT relative to the vocal
    within +-0.5 s of the note? Notes without a local reference (a cappella passages inside an
    accompanied song) are not scored on Axis 1. Returns (mask, local band level per note),
    in note order. Without a trusted accompaniment every note is False.
    """
    n = len(notes)
    if not ctx.has_accompaniment:
        return [False] * n, [None] * n
    if ctx.accompaniment_band_energy is None or ctx.vocal_band_energy is None:
        return [True] * n, [None] * n
    lv = note_local_levels(ctx.accompaniment_band_energy, ctx.vocal_band_energy, ctx.frame_times,
                           [float(s["start"]) for s in notes], [float(s["end"]) for s in notes])
    mask = [bool(np.isfinite(x) and x >= LEVEL_ABSENT) for x in lv]
    return mask, [float(x) if np.isfinite(x) else None for x in lv]
