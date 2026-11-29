"""
Is there a trustworthy harmonic reference in the separated accompaniment?

Replaces the single full-band RMS ratio (other / vocals >= 0.04) used before the v2
harmonic profile. That guard failed in both directions on synthetic end-to-end tests
(ml/experiments/axis1_synthetic_audio_validation/):
  - an a cappella through Demucs left residue in `other` at 9.3% of the vocal's full-band
    RMS (mostly fricative / reverb energy above 4 kHz), so it passed and both Axis 1
    methods returned confident scores against residue;
  - a genuine accompaniment at -30 dB measured 2.45% on clean stems and was rejected.

Two properties, measured on the stems the backend already has, decide instead:

  level   band-limited (60-4000 Hz) accompaniment-to-vocal amplitude ratio. Restricting to
          the pitched band removes the fricative / breath / reverb residue that dominated
          the full-band ratio (a cappella residue: 0.093 full band -> 0.0049 in band).
  chord   share of vocal-active time in which the accompaniment chroma passes chord_v1's
          own frozen excess-fit gate (CHORD status, fixed 0.5 s grid, beat-independent).
          Separation residue of a voice is mostly uninformative or single-note chroma
          (a cappella residue: 0.13); genuine accompaniment had 0.77-0.96 on every
          synthetic case.

Decision (first match):
  NOT_ASSESSED   no vocal stem supplied                         -> trusted (previous behaviour)
  ABSENT         level < LEVEL_ABSENT (~2x the residue ceiling)  -> not trusted
  PRESENT        level >= LEVEL_CLEAR                            -> trusted
  PRESENT_QUIET  LEVEL_ABSENT <= level < LEVEL_CLEAR, chord >= CHORD_MIN_QUIET  -> trusted
  RESIDUE_ONLY   LEVEL_ABSENT <= level < LEVEL_CLEAR, chord <  CHORD_MIN_QUIET  -> not trusted

The chord criterion is applied ONLY in the quiet zone: real songs at normal level have
chord shares as low as 0.10 (the 63-song store), so using it at normal level would reject
real music. The thresholds come from a small synthetic set (14 recordings plus variants) and
the 63-song chord-share distribution; they are margins around those measurements, not a
validated decision rule for arbitrary recordings.

Known blind spot: if the separator assigns the *whole* voice to `other` (seen with an
unrealistic synthetic voice), the level looks like a real mix and is accepted as PRESENT.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

import numpy as np

BAND_HZ = (60.0, 4000.0)
STFT_N_FFT = 2048
STFT_HOP = 512

# Band-limited accompaniment / vocal amplitude ratio.
# Measured (synthetic, Demucs htdemucs): a cappella residue 0.0043-0.0052 on 5 recordings; genuine
# accompaniment at -45 dB 0.0045 (indistinguishable from residue), -30 dB 0.025, -20 dB 0.079-0.088,
# -12 dB 0.20, normal mixes 0.59-1.47.
# LEVEL_ABSENT = about 2x the highest residue measured: below it, accompaniment cannot be shown to
# dominate the separation residue of the voice, so it is not trusted. (Set post hoc: the first
# value, 0.002, sat below the residue ceiling and admitted the -45 dB case with a -20 c residue-
# contaminated tuning estimate and 23% exact chords.) LEVEL_CLEAR ~20x above the residue.
LEVEL_ABSENT = 0.01
LEVEL_CLEAR = 0.10

# Share of vocal-active time with CHORD evidence, required only in the quiet zone.
# Measured: residue 0.13 (Demucs) and 0.26 (voice misassigned to `other`); genuine synthetic
# accompaniment 0.77-0.96. Real songs at normal level range 0.10-0.9 (median 0.50), which is
# why this criterion is never applied above LEVEL_CLEAR.
CHORD_MIN_QUIET = 0.50
CHORD_GRID_S = 0.5

# Vocal activity: frames whose band energy exceeds this fraction of the 95th percentile.
VOCAL_ACTIVE_REL = 0.01
# Diagnostic only: windows of vocal-active time where the local accompaniment level is this low.
LOCAL_LOW_LEVEL = 0.01
LOCAL_WINDOW_S = 2.0

TRUSTED_STATUSES = ("PRESENT", "PRESENT_QUIET", "NOT_ASSESSED")
REASONS = {
    "NOT_ASSESSED": "no vocal stem supplied; accompaniment assumed present (previous behaviour)",
    "ABSENT": "accompaniment absent, or too faint to distinguish from vocal separation residue",
    "PRESENT": "accompaniment clearly present",
    "PRESENT_QUIET": "quiet accompaniment with chord structure",
    "RESIDUE_ONLY": "accompaniment too quiet and too unstructured to distinguish from vocal separation residue",
}


@dataclass(frozen=True)
class AccompanimentAssessment:
    status: str
    trusted: bool
    reason: str
    level_ratio_band: Optional[float] = None
    chord_evidence_share: Optional[float] = None
    vocal_active_s: Optional[float] = None
    local_low_level_share: Optional[float] = None
    thresholds: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _band_energy(y: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    S = np.abs(librosa.stft(np.ascontiguousarray(y, dtype=np.float32), n_fft=STFT_N_FFT, hop_length=STFT_HOP)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=STFT_N_FFT)
    band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    return S[band].sum(axis=0)


def _thresholds() -> Dict[str, float]:
    return {"level_absent": LEVEL_ABSENT, "level_clear": LEVEL_CLEAR, "chord_min_quiet": CHORD_MIN_QUIET}


def _make(status: str, **kw) -> AccompanimentAssessment:
    return AccompanimentAssessment(status=status, trusted=status in TRUSTED_STATUSES, reason=REASONS[status],
                                   thresholds=_thresholds(), **kw)


def chord_evidence_share(salience: np.ndarray, frame_times: np.ndarray, active_mask: Optional[np.ndarray]) -> Optional[float]:
    """Share of (vocal-active) time whose 0.5 s grid segment has CHORD status under chord_v1's frozen gate."""
    import axis1_chord as AX
    if salience.ndim != 2 or salience.shape[1] == 0 or not np.all(np.isfinite(salience)):
        return None
    edges = AX.beat_segments(frame_times, np.zeros(0))        # < 2 beats -> fixed 0.5 s grid
    v = AX.segment_mean_chroma(salience, frame_times, edges)
    st = AX.segment_state(v)
    seg = np.diff(edges)
    if active_mask is not None and active_mask.size == frame_times.size and active_mask.any():
        idx = np.clip(np.searchsorted(edges, frame_times, side="right") - 1, 0, len(seg) - 1)
        active_seg = np.bincount(idx[active_mask], minlength=len(seg)) > 0
    else:
        active_seg = np.ones(len(seg), dtype=bool)
    tot = float(seg[active_seg].sum())
    if tot <= 0:
        return None
    return float(seg[active_seg & (st.status == AX.STATUS_CHORD)].sum() / tot)


def band_energies(other: np.ndarray, vocals: np.ndarray, sr: int):
    """Per-STFT-frame (hop 512 = the chroma hop) pitched-band energy of accompaniment and vocal."""
    n = min(other.size, vocals.size)
    return _band_energy(other[:n], sr), _band_energy(vocals[:n], sr)


# Per-note local reference: a note is scored only if, around it, the accompaniment's band level
# reaches LEVEL_ABSENT relative to the vocal (same floor as the song-level guard). Catches
# unaccompanied passages (a cappella intros / breaks) inside an otherwise accompanied song.
LOCAL_CONTEXT_S = 0.5


def note_local_levels(acc_energy: np.ndarray, voc_energy: np.ndarray, frame_times: np.ndarray,
                      starts, ends) -> np.ndarray:
    """Band amplitude ratio over [start - 0.5 s, end + 0.5 s] for each note (NaN if no vocal energy)."""
    k = min(acc_energy.size, voc_energy.size, frame_times.size)
    t, ea, ev = frame_times[:k], acc_energy[:k], voc_energy[:k]
    ca, cv = np.concatenate([[0.0], np.cumsum(ea)]), np.concatenate([[0.0], np.cumsum(ev)])
    out = np.full(len(starts), np.nan)
    for i, (a, b) in enumerate(zip(starts, ends)):
        i0 = int(np.searchsorted(t, a - LOCAL_CONTEXT_S, side="left"))
        i1 = int(np.searchsorted(t, b + LOCAL_CONTEXT_S, side="right"))
        sa, sv = ca[i1] - ca[i0], cv[i1] - cv[i0]
        if sv > 0:
            out[i] = float(np.sqrt(sa / sv))
    return out


def assess_accompaniment(other: np.ndarray, vocals: Optional[np.ndarray], sr: int,
                         salience: np.ndarray, frame_times: np.ndarray) -> AccompanimentAssessment:
    """
    other, vocals: mono waveforms at `sr` (the chroma rate). salience/frame_times: the
    accompaniment CENS the backend will score against (used for the chord criterion).
    """
    if vocals is None or vocals.size == 0:
        return _make("NOT_ASSESSED")
    n = min(other.size, vocals.size)
    eo = _band_energy(other[:n], sr)
    ev = _band_energy(vocals[:n], sr)
    if not np.any(ev > 0):
        return _make("NOT_ASSESSED")
    level = float(np.sqrt(eo.sum() / ev.sum()))
    active = ev > VOCAL_ACTIVE_REL * np.percentile(ev, 95)
    hop_s = STFT_HOP / sr
    # local level diagnostic (partial a cappella sections)
    w = max(1, int(round(LOCAL_WINDOW_S / hop_s)))
    lows, wins = 0, 0
    for a in range(0, eo.size, w):
        m = active[a:a + w]
        if m.sum() < 0.25 * w:
            continue
        wins += 1
        loc = np.sqrt(eo[a:a + w][m].sum() / max(ev[a:a + w][m].sum(), 1e-30))
        lows += int(loc < LOCAL_LOW_LEVEL)
    common = {"level_ratio_band": level, "vocal_active_s": float(active.sum() * hop_s),
              "local_low_level_share": (lows / wins) if wins else None}
    if level < LEVEL_ABSENT:
        return _make("ABSENT", **common)
    # map STFT-frame activity onto the chroma frames (same hop, same rate)
    am = np.zeros(frame_times.size, dtype=bool)
    k = min(am.size, active.size)
    am[:k] = active[:k]
    ch = chord_evidence_share(salience, frame_times, am)
    common["chord_evidence_share"] = ch
    if level >= LEVEL_CLEAR:
        return _make("PRESENT", **common)
    if ch is not None and ch >= CHORD_MIN_QUIET:
        return _make("PRESENT_QUIET", **common)
    return _make("RESIDUE_ONLY", **common)
