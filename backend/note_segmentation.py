"""
Canonical note segmentation: frames of a CREPE pitch track -> sung notes.

This is the single production segmentation. It implements the configuration selected
and validated during the Axis 2 research (ml/audits/axis2_segmentation_v2/,
`gapv1local_g0.5_s100`; formerly `note_segmentation_v2.CANONICAL_CONFIG`). The 63-song
feature store (data/main_data/*/notes.npz, schema 2) and the Axis 2 training data were
built with exactly this algorithm, so the notes production scores are the notes the Axis 2
model was trained on. `ml/experiments/backend_consolidation/segmentation_parity.py`
re-derives every stored notes.npz from its harmony.npz and checks it array for array.

Three boundary rules, applied in order:

  1. Hard gap. Any elapsed gap longer than HARD_GAP_S between consecutive voiced frames
     ends the note unconditionally. (The earlier v1 algorithm walked voiced frames by
     position and never looked at time, so it bridged rests of any length -- up to 10.4 s
     -- and 12.1% of its notes were clearly invalid; ml/audits/axis2_segmentation_tail/.)
  2. Short-gap rule. Inside a hard-gap-free region, a shorter unvoiced gap splits the note
     only if the pitch resumes somewhere else: the median of up to GAP_CONTEXT_FRAMES
     contiguous frames after the gap differs from the median of up to GAP_CONTEXT_FRAMES
     contiguous frames before it by more than SEPARATION_CENTS.
  3. Semitone commit (inherited from v1). Within each piece, a new note is committed only
     after more than TRIGGER_FRAMES consecutive voiced frames sit DRIFT_CENTS or more from
     the current target and agree on the same different semitone. This keeps vibrato and
     jitter from splitting one note into many.

Pieces with fewer than MIN_SEGMENT_VOICED_FRAMES voiced frames are dropped. A note's target
semitone is the rounded median of its core (middle 60%) rather than its first frame,
because onsets are where scoops live.

Contract: NaN in the frequency array means unvoiced (set by preprocess.detect_pitch).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------- shared pitch helpers
#
# These are also imported by the feature-store tooling (scripts/main_data_io.py,
# scripts/build_axis2_ml_dataset.py), by the frozen Axis 2 research code
# (ml/baselines/ridge_baseline.py, the natural-offset experiment, ...), and by
# axis2_features.py. Changing any of them changes the Axis 2 model's input features.

CORE_TRIM_FRACTION = 0.20      # core = middle 60% of a note's frames, excluding scoops and releases
MIN_VOICED_FOR_CORE = 10       # shorter notes use every frame as their core


def hz_to_midi_float(hz: np.ndarray | float, tuning_semitones: float = 0.0) -> np.ndarray | float:
    return 69.0 + 12.0 * np.log2(np.asarray(hz, dtype=float) / 440.0) - tuning_semitones


def midi_to_hz(midi: float, tuning_semitones: float = 0.0) -> float:
    return float(440.0 * (2.0 ** ((float(midi) + tuning_semitones - 69.0) / 12.0)))


def cents_diff(artist_hz: np.ndarray, target_hz: float) -> np.ndarray:
    return 1200.0 * np.log2(np.asarray(artist_hz, dtype=float) / float(target_hz))


def _core_slice(values: np.ndarray) -> np.ndarray:
    """Middle 60% of a per-frame array by index (the whole array below MIN_VOICED_FOR_CORE frames)."""
    n = values.size
    if n < MIN_VOICED_FOR_CORE:
        return values
    trim = int(np.floor(n * CORE_TRIM_FRACTION))
    lo, hi = trim, n - trim
    return values if hi <= lo + 1 else values[lo:hi]


PC_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def midi_note_name(midi: int) -> str:
    return f"{PC_NAMES[int(midi) % 12]}{int(midi) // 12 - 1}"


# ---------------------------------------------------------------- boundary constants

MIN_SEGMENT_VOICED_FRAMES = 3

HARD_GAP_S = 0.5               # rule 1
SEPARATION_CENTS = 100.0       # rule 2: pitch change across a short gap that splits
GAP_CONTEXT_FRAMES = 10        # rule 2: ~one vibrato cycle each side of the gap
SHORT_GAP_HOPS = 1.5           # rule 2: a "gap" is any step longer than 1.5 hops

DRIFT_CENTS = 40.0             # rule 3: hysteresis threshold for a candidate new note
TRIGGER_FRAMES = 3             # rule 3: needs TRIGGER_FRAMES + 1 agreeing frames (~80 ms) to commit


# ---------------------------------------------------------------- rule 2


def _contiguous_end(t: np.ndarray, k: int, limit: int, short_gap: float) -> int:
    """End (exclusive) of the gap-free run starting at k, capped at k + limit."""
    e = min(t.size, k + limit)
    gaps = np.flatnonzero(np.diff(t[k:e]) > short_gap)
    return k + int(gaps[0]) + 1 if gaps.size else e


def _contiguous_start(t: np.ndarray, k: int, floor: int, short_gap: float) -> int:
    """Start of the gap-free run ending at k - 1, no earlier than `floor`."""
    gaps = np.flatnonzero(np.diff(t[floor:k]) > short_gap)
    return floor + int(gaps[-1]) + 1 if gaps.size else floor


def _short_gap_pieces(p: np.ndarray, t: np.ndarray, hop_s: float) -> List[Tuple[int, int]]:
    """
    Split one hard-gap-free region at short gaps the pitch does not resume across.
    `p` is tuning-corrected pitch in cents (MIDI * 100), `t` the voiced-frame times.
    Returns [start, end) ranges into the region.
    """
    n = p.size
    short_gap = SHORT_GAP_HOPS * hop_s
    bounds: List[Tuple[int, int]] = []
    note_start = 0
    for k in range(1, n):
        if t[k] - t[k - 1] > short_gap:
            before = float(np.median(p[_contiguous_start(t, k, max(note_start, k - GAP_CONTEXT_FRAMES), short_gap) : k]))
            after = float(np.median(p[k : _contiguous_end(t, k, GAP_CONTEXT_FRAMES, short_gap)]))
            if abs(after - before) > SEPARATION_CENTS:
                bounds.append((note_start, k))
                note_start = k
    bounds.append((note_start, n))
    return bounds


# ---------------------------------------------------------------- rule 3


def _semitone_commit_pieces(freqs: np.ndarray, tuning_semitones: float) -> List[np.ndarray]:
    """
    v1's hysteresis commit over one piece. `freqs` is a contiguous slice of the frame
    array (NaN = unvoiced). Returns each sub-note's voiced frame indices into the slice,
    dropping sub-notes with fewer than MIN_SEGMENT_VOICED_FRAMES voiced frames.

    Boundaries are tracked in voiced-frame positions, not raw frame indices, so
    interleaved unvoiced frames cannot displace them.
    """
    voiced_positions = np.flatnonzero(~np.isnan(freqs))
    if voiced_positions.size == 0:
        return []

    out: List[np.ndarray] = []
    seg_start_pos = 0
    current_note = int(np.round(hz_to_midi_float(freqs[voiced_positions[0]], tuning_semitones)))
    cand_note: Optional[int] = None
    cand_start_pos: Optional[int] = None
    cand_count = 0

    def flush(end_pos_exclusive: int) -> None:
        idx = voiced_positions[seg_start_pos:end_pos_exclusive]
        if idx.size >= MIN_SEGMENT_VOICED_FRAMES:
            out.append(idx.copy())

    for pos in range(1, voiced_positions.size):
        i = voiced_positions[pos]
        target_hz = midi_to_hz(current_note, tuning_semitones)
        drift = abs(float(cents_diff(np.array([freqs[i]]), target_hz)[0]))
        if drift < DRIFT_CENTS:
            cand_note, cand_start_pos, cand_count = None, None, 0
            continue
        proposed = int(np.round(hz_to_midi_float(freqs[i], tuning_semitones)))
        if proposed == current_note:
            cand_note, cand_start_pos, cand_count = None, None, 0
            continue
        if cand_note != proposed:
            cand_note, cand_start_pos, cand_count = proposed, pos, 1
        else:
            cand_count += 1
        if cand_count > TRIGGER_FRAMES:
            flush(cand_start_pos)
            seg_start_pos = cand_start_pos
            current_note = cand_note
            cand_note, cand_start_pos, cand_count = None, None, 0

    flush(voiced_positions.size)
    return out


# ---------------------------------------------------------------- notes


def _make_note(note_id: int, idx: np.ndarray, times: np.ndarray, freqs: np.ndarray,
               confidence: Optional[np.ndarray], tuning_semitones: float, hop_s: float) -> Dict:
    hz = freqs[idx]
    midi_float = np.asarray(hz_to_midi_float(hz, tuning_semitones), dtype=float)
    target = int(np.round(np.median(_core_slice(midi_float))))
    cents = cents_diff(hz, midi_to_hz(target, tuning_semitones))
    start, end = float(times[idx[0]]), float(times[idx[-1]])
    return {
        "note_id": int(note_id),
        "start": start,
        "end": end,
        # Span from the first to the last voiced frame. This is the duration the Axis 2
        # model was trained on (feature-store `duration_s`) and the weight Axis 1 uses.
        "duration_s": float(end - start),
        # Voiced time actually inside the note: one hop per voiced frame.
        "voiced_duration_s": float(idx.size * hop_s),
        "target_note": target,
        "pitch_class": target % 12,
        "note_name": midi_note_name(target),
        "n_voiced_frames": int(idx.size),
        "median_cents": float(np.median(cents)),
        "core_median_cents": float(np.median(_core_slice(cents))),
        # Per-frame contour (numpy; never serialized in the normal API response).
        "frame_indices": idx.astype(np.int64),
        "frame_times": np.asarray(times[idx], dtype=np.float64),
        "f0_hz": np.asarray(hz, dtype=np.float64),
        "cents": np.asarray(cents, dtype=np.float64),
        "confidence": None if confidence is None else np.asarray(confidence[idx], dtype=np.float64),
    }


def segment_notes(
    times: np.ndarray,
    freqs: np.ndarray,
    tuning_semitones: float = 0.0,
    confidence: Optional[np.ndarray] = None,
) -> List[Dict]:
    """
    Group voiced frames into notes. `freqs` uses NaN for unvoiced frames; `confidence`
    (same length, not masked) is attached per frame when given. Returns notes in time
    order as plain dicts (see _make_note for the fields), with `note_id` = position.
    """
    times = np.asarray(times, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    if confidence is not None:
        confidence = np.asarray(confidence, dtype=float)
        if confidence.shape != freqs.shape:
            raise ValueError("confidence and freqs must have the same shape")

    vp = np.flatnonzero(~np.isnan(freqs))
    if vp.size == 0:
        return []

    hop_s = float(np.median(np.diff(times))) if times.size > 1 else 0.02
    t = times[vp]
    p = 100.0 * np.asarray(hz_to_midi_float(freqs[vp], tuning_semitones), dtype=float)

    cuts = np.flatnonzero(np.diff(t) > HARD_GAP_S) + 1
    region_edges = np.concatenate(([0], cuts, [vp.size]))

    pieces: List[np.ndarray] = []      # raw frame indices
    for r0, r1 in zip(region_edges[:-1], region_edges[1:]):
        for a, b in _short_gap_pieces(p[r0:r1], t[r0:r1], hop_s):
            lo, hi = vp[r0 + a], vp[r0 + b - 1] + 1
            for idx in _semitone_commit_pieces(freqs[lo:hi], tuning_semitones):
                pieces.append(idx + lo)

    notes: List[Dict] = []
    for idx in pieces:
        if idx.size < MIN_SEGMENT_VOICED_FRAMES:
            continue
        notes.append(_make_note(len(notes), idx, times, freqs, confidence, tuning_semitones, hop_s))
    return notes
