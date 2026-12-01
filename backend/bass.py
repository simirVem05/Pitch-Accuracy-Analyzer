"""
Bass pitch evidence from the Demucs bass stem, per beat segment.

  extract_bass_track   librosa pYIN on the bass stem resampled to 22.05 kHz, 30-400 Hz, 4096-sample frames,
                       10 ms hop. NO high-pass: the vocal tracker's 85 Hz filter would remove E1-E2.
                       Pitch classes use the SHARED accompaniment tuning, the same grid as the chroma and
                       the vocal note targets.
  aggregate_longest    per segment, the longest contiguous run of one pitch class among frames that pYIN
                       calls voiced with voiced probability >= 0.1:  b_t = one-hot(pitch class),
                       q_t = run length / frames in the segment (0 when there is no voiced run).

Port of the frozen research implementation (ml/experiments/axis1_bass_aware_inference/bass_extract.py
`pyin_track` and bassagg.py `aggregate(..., "longest", 0.1)`), selected on dev
(docs/research/bass-aware-chord-inference/bass_temporal_aggregation.md): per-beat bass pitch class
96-98 % correct on dev Demucs stems when separation works; the run share separates right from wrong
(AUROC 0.89-0.95) and stays near 0 on bass-free segments (mean 0.06), unlike CREPE, which reports
confident pitch on silence. The bass never touches a sung note; it only re-weights chord hypotheses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import librosa
import numpy as np

BASS_SR = 22050
BASS_FMIN_HZ = 30.0          # below E1 (41.2 Hz) with margin; five-string B0 (30.9 Hz) is at the edge
BASS_FMAX_HZ = 400.0         # above G4; higher pitches in the bass stem are leakage or harmonics
BASS_FRAME = 4096            # 186 ms: several periods even at 30 Hz
BASS_HOP = 220               # 10 ms at 22.05 kHz
BASS_VOICED_PROB_MIN = 0.1   # frame threshold before run aggregation (dev-selected with 'longest')
# Above this many samples the stem is processed anyway; pYIN costs ~8 s of CPU per minute of audio.


@dataclass(frozen=True)
class BassTrack:
    time: np.ndarray          # (n,) frame times, seconds
    f0_hz: np.ndarray         # (n,) NaN where pYIN reports unvoiced or out of range
    voiced_prob: np.ndarray   # (n,) pYIN voiced probability in [0, 1]
    pitch_class: np.ndarray   # (n,) int, -1 where unvoiced
    tuning_semitones: float
    seconds: float = 0.0      # extraction time

    @property
    def voiced_share(self) -> float:
        return float(np.mean(self.pitch_class >= 0)) if self.pitch_class.size else 0.0


def pitch_class_from_f0(f0: np.ndarray, tuning_semitones: float) -> np.ndarray:
    m = 69 + 12 * np.log2(np.where(np.isfinite(f0) & (f0 > 0), f0, np.nan) / 440.0) - tuning_semitones
    return np.where(np.isfinite(m), np.round(m) % 12, -1).astype(int)


def empty_track(tuning_semitones: float) -> BassTrack:
    z = np.zeros(0)
    return BassTrack(z, z, z, np.zeros(0, dtype=int), float(tuning_semitones))


def extract_bass_track(y: np.ndarray, sr: int, tuning_semitones: float) -> BassTrack:
    """Mono (or (n, channels)) waveform at `sr` -> pYIN bass track. An empty or all-zero stem gives a track
    with no voiced frames, never an error."""
    import time
    t0 = time.perf_counter()
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1 if y.shape[1] <= 8 else 0).astype(np.float32)
    if y.size == 0 or not np.any(np.abs(y) > 0):
        n = int(np.ceil(y.size * BASS_SR / max(sr, 1) / BASS_HOP)) + 1 if y.size else 0
        t = librosa.frames_to_time(np.arange(n), sr=BASS_SR, hop_length=BASS_HOP)
        return BassTrack(t, np.full(n, np.nan), np.zeros(n), np.full(n, -1, dtype=int), float(tuning_semitones),
                         time.perf_counter() - t0)
    if sr != BASS_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=BASS_SR)
    y = np.ascontiguousarray(y, dtype=np.float32)
    f, vflag, vprob = librosa.pyin(y, fmin=BASS_FMIN_HZ, fmax=BASS_FMAX_HZ, sr=BASS_SR,
                                   frame_length=BASS_FRAME, hop_length=BASS_HOP)
    t = librosa.frames_to_time(np.arange(len(f)), sr=BASS_SR, hop_length=BASS_HOP)
    conf = np.nan_to_num(vprob)
    f = np.where(vflag, f, np.nan)
    return BassTrack(np.asarray(t, float), np.asarray(f, float), np.asarray(conf, float),
                     pitch_class_from_f0(f, tuning_semitones), float(tuning_semitones), time.perf_counter() - t0)


def _runs(pc: np.ndarray):
    out, s = [], 0
    for i in range(1, len(pc) + 1):
        if i == len(pc) or pc[i] != pc[s]:
            out.append((s, i, pc[s]))
            s = i
    return out


def aggregate_longest(track: BassTrack, edges: np.ndarray, thr: float = BASS_VOICED_PROB_MIN) -> Tuple[np.ndarray, np.ndarray]:
    """
    -> b (n_segments, 12) one-hot bass pitch class (uniform where none), q (n_segments,) in [0, 1].

    Frames belong to segment j when edges[j] <= t < edges[j+1] (searchsorted, left side). The first of
    equally long runs wins. Segments with no frames, or no voiced frame >= thr, get q = 0.
    """
    n = len(edges) - 1
    B = np.full((n, 12), 1 / 12.0)
    q = np.zeros(n)
    if n <= 0 or track.time.size == 0:
        return B, q
    t, conf, pc = track.time, track.voiced_prob, track.pitch_class.astype(int)
    lo = np.searchsorted(t, edges[:-1])
    hi = np.searchsorted(t, edges[1:])
    for i in range(n):
        a, b = lo[i], hi[i]
        if b <= a:
            continue
        v = (pc[a:b] >= 0) & (conf[a:b] >= thr)
        best = None
        for s, e, val in _runs(np.where(v, pc[a:b], -1)):
            if val >= 0 and (best is None or e - s > best[1] - best[0]):
                best = (s, e, val)
        if best:
            B[i] = 0.0
            B[i, best[2]] = 1.0
            q[i] = float(np.clip((best[1] - best[0]) / (b - a), 0, 1))
    return B, q
