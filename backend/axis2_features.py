"""
Runtime feature extraction for the frozen Axis 2 V3 model. An exact port of the training
feature code; no feature is approximated, reordered, rescaled or dropped.

  RF (24 features)        ml/baselines/ridge_baseline.py: extract_features / FEATURES
  natural offset (71)     ml/experiments/axis2_v2_natural_offset/natural_offset_feature_experiment.py:
                          contour_features (groups A-F, 61) + context_features (group G, 10);
                          the selected feature set is "ALL", i.e. every column in ALL_NAMES order
  gate (20)               ml/experiments/axis2_v2_dynamic_hybrid/dynamic_hybrid.py: gate_inputs, with
                          the RF prediction in the slot the V2 gate called "ridge"

Inputs per note are exactly what the training data held per example:
  cents        per-frame cents of the note's voiced frames from its tuning-corrected 12-TET
               target (note_segmentation: cents_diff(f0, midi_to_hz(target, tuning)))
  confidence   per-frame CREPE confidence of the same frames (continuous; never a filter)
  duration_s   last voiced frame time - first voiced frame time (note-span duration)
  target_midi  the note's rounded core-median semitone
Group G (context) uses only the neighbouring notes' target MIDI and timing from the same
recording's own segmentation -- never their cents -- so it is fully available at inference
from a single upload and does not leak the unknown deviation.

Parity with the research implementation is verified by
ml/experiments/backend_consolidation/axis2_parity.py.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from note_segmentation import _core_slice


REGION_FRACTION = 0.20          # onset / release regions: first / last max(1, floor(0.2 n)) frames
AUTOCORR_MIN_FRAMES = 20
CENTER_ROUND_DECIMALS = 9       # removes ~1e-14 float noise a constant shift introduces (see source)

RF_FEATURES: Tuple[str, ...] = (
    "full_median_cents", "core_median_cents", "mean_cents", "confidence_weighted_mean_cents",
    "std_cents", "mad_cents", "iqr_cents",
    "p10_cents", "p25_cents", "p75_cents", "p90_cents", "p90_minus_p10_cents",
    "onset_minus_middle_cents", "release_minus_middle_cents", "release_minus_onset_cents",
    "linear_slope_cents_per_note",
    "mean_confidence", "median_confidence", "p25_confidence", "min_confidence",
    "duration_s", "frame_count", "log1p_frame_count",
    "target_midi",
)

NATURAL_GROUPS: Dict[str, Tuple[str, ...]] = {
    "A_metadata": ("duration_s", "frame_count", "log1p_frame_count", "target_midi", "pitch_class_sin", "pitch_class_cos"),
    "B_centered_distribution": ("mean_c", "median_c", "std_c", "mad_c", "iqr_c", "p10_c", "p25_c", "p75_c", "p90_c",
                                "p90_minus_p10_c", "frac_within_5", "frac_within_10", "frac_within_20", "frac_within_30"),
    "C_temporal_shape": ("slope_c", "onset_median_c", "middle_median_c", "release_median_c", "onset_minus_middle",
                         "release_minus_middle", "release_minus_onset", "first_minus_second_half", "curvature"),
    "D_movement": ("mean_abs_d1", "median_abs_d1", "std_d1", "p90_abs_d1", "mean_abs_d2", "median_abs_d2",
                   "max_abs_d1", "frac_pos_steps", "frac_neg_steps", "direction_changes", "direction_change_rate"),
    "E_drift_oscillation": ("detrended_std", "detrended_mad", "detrended_iqr", "zero_crossings", "zero_crossing_rate",
                            "turning_points", "turning_point_rate", "acf_peak", "acf_peak_lag", "acf_eligible"),
    "F_confidence": ("conf_mean", "conf_median", "conf_std", "conf_p25", "conf_min", "conf_onset", "conf_middle",
                     "conf_release", "conf_onset_minus_middle", "conf_release_minus_middle", "conf_vs_abs_d1_corr"),
    "G_prev_context": ("interval_in", "abs_interval_in", "prev_duration", "gap_before", "has_previous"),
    "G_next_context": ("interval_out", "abs_interval_out", "next_duration", "gap_after", "has_next"),
}
NATURAL_FEATURES: Tuple[str, ...] = tuple(f for g in NATURAL_GROUPS.values() for f in g)
NATURAL_COL = {f: i for i, f in enumerate(NATURAL_FEATURES)}
N_CONTOUR = len(NATURAL_FEATURES) - 10

GATE_PRED_FEATURES = ("rf_prediction", "natural_prediction", "abs_rf_prediction", "abs_natural_prediction",
                      "rf_minus_natural", "abs_rf_minus_natural", "observed_core_median", "abs_observed_core_median")
# gate input name -> natural-offset column it is copied from
GATE_META_FEATURES = {"duration_seconds": "duration_s", "frame_count": "frame_count", "log1p_frame_count": "log1p_frame_count",
                      "target_midi": "target_midi", "previous_interval": "interval_in", "next_interval": "interval_out",
                      "abs_previous_interval": "abs_interval_in", "abs_next_interval": "abs_interval_out",
                      "gap_before": "gap_before", "gap_after": "gap_after", "has_previous": "has_previous", "has_next": "has_next"}
GATE_FEATURES: Tuple[str, ...] = GATE_PRED_FEATURES + tuple(GATE_META_FEATURES)


# ---------------------------------------------------------------- RF (ridge_baseline.extract_features)


def rf_features(cents: np.ndarray, conf: np.ndarray, duration_s: float, target_midi: int) -> np.ndarray:
    n = cents.size
    med = float(np.median(cents))
    p10, p25, p75, p90 = (float(v) for v in np.percentile(cents, (10, 25, 75, 90)))
    wsum = float(np.sum(conf))
    mean = float(np.mean(cents))
    wmean = float(np.sum(cents * conf) / wsum) if wsum > 0 else mean
    k = max(1, int(np.floor(REGION_FRACTION * n)))
    middle = cents[k:n - k] if n - 2 * k >= 1 else cents
    onset_m, mid_m, rel_m = float(np.median(cents[:k])), float(np.median(middle)), float(np.median(cents[n - k:]))
    if n >= 2:
        x = np.linspace(0.0, 1.0, n)
        xc = x - x.mean()
        slope = float(np.sum(xc * (cents - mean)) / np.sum(xc * xc))
    else:
        slope = 0.0
    return np.array([
        med, float(np.median(_core_slice(cents))), mean, wmean,
        float(np.std(cents)), float(np.median(np.abs(cents - med))), p75 - p25,
        p10, p25, p75, p90, p90 - p10,
        onset_m - mid_m, rel_m - mid_m, rel_m - onset_m,
        slope,
        float(np.mean(conf)), float(np.median(conf)), float(np.percentile(conf, 25)), float(np.min(conf)),
        float(duration_s), float(n), float(np.log1p(n)),
        float(target_midi),
    ], dtype=np.float64)


# ---------------------------------------------------------------- natural offset, groups A-F


def _sign_changes(v: np.ndarray) -> int:
    s = np.sign(v[v != 0])
    return int(np.count_nonzero(s[1:] != s[:-1])) if s.size > 1 else 0


def natural_contour_features(cents: np.ndarray, conf: np.ndarray, duration: float, midi: int) -> Tuple[np.ndarray, float]:
    """Groups A-F from the note's own contour, centered on its core median. Returns (61 features, core median)."""
    n = cents.size
    core = float(np.median(_core_slice(cents)))
    c = np.round(cents - core, CENTER_ROUND_DECIMALS)
    x = np.linspace(0.0, 1.0, n)
    k = max(1, int(np.floor(REGION_FRACTION * n)))
    mid = slice(k, n - k) if n - 2 * k >= 1 else slice(0, n)
    on, rel = c[:k], c[n - k:]
    xc = x - x.mean()
    slope = float(np.sum(xc * (c - c.mean())) / np.sum(xc * xc)) if n >= 2 else 0.0
    trend = c.mean() + slope * xc
    det = c - trend
    d1 = np.diff(c)
    d2 = np.diff(d1)
    ad1 = np.abs(d1)
    nz = d1[d1 != 0]
    med = float(np.median(c))
    q10, q25, q75, q90 = np.percentile(c, (10, 25, 75, 90))
    dq25, dq75 = np.percentile(det, (25, 75))
    half = n // 2

    acf_peak, acf_lag, eligible = 0.0, 0.0, 0.0
    if n >= AUTOCORR_MIN_FRAMES:
        z = det - det.mean()
        den = float(np.sum(z * z))
        if den > 1e-12:
            eligible = 1.0
            lags = np.arange(2, n // 2 + 1)
            ac = np.array([np.sum(z[:-L] * z[L:]) / den for L in lags])
            j = int(np.argmax(ac))
            if ac[j] > 0:
                acf_peak, acf_lag = float(ac[j]), float(lags[j])

    corr = 0.0
    if n >= 5:
        a, b = conf[1:], ad1
        if np.std(a) > 0 and np.std(b) > 0:
            corr = float(np.corrcoef(a, b)[0, 1])

    pc = int(midi) % 12
    feats = [
        # A
        float(duration), float(n), float(np.log1p(n)), float(midi), np.sin(2 * np.pi * pc / 12), np.cos(2 * np.pi * pc / 12),
        # B
        float(c.mean()), med, float(np.std(c)), float(np.median(np.abs(c - med))), float(q75 - q25),
        float(q10), float(q25), float(q75), float(q90), float(q90 - q10),
        *(float(np.mean(np.abs(c) <= t)) for t in (5, 10, 20, 30)),
        # C
        slope, float(np.median(on)), float(np.median(c[mid])), float(np.median(rel)),
        float(np.median(on) - np.median(c[mid])), float(np.median(rel) - np.median(c[mid])), float(np.median(rel) - np.median(on)),
        float(np.median(c[:half]) - np.median(c[half:])) if half >= 1 else 0.0,
        float(np.mean(c[mid]) - (np.mean(on) + np.mean(rel)) / 2),
        # D
        float(ad1.mean()), float(np.median(ad1)), float(np.std(d1)), float(np.percentile(ad1, 90)),
        float(np.mean(np.abs(d2))) if d2.size else 0.0, float(np.median(np.abs(d2))) if d2.size else 0.0,
        float(ad1.max()), float(np.mean(d1 > 0)), float(np.mean(d1 < 0)),
        float(_sign_changes(d1)), float(_sign_changes(d1)) / max(1, nz.size - 1),
        # E
        float(np.std(det)), float(np.median(np.abs(det - np.median(det)))), float(dq75 - dq25),
        float(_sign_changes(c)), float(_sign_changes(c)) / (n - 1),
        float(_sign_changes(np.diff(det))), float(_sign_changes(np.diff(det))) / max(1, n - 2),
        acf_peak, acf_lag, eligible,
        # F
        float(conf.mean()), float(np.median(conf)), float(np.std(conf)), float(np.percentile(conf, 25)), float(conf.min()),
        float(conf[:k].mean()), float(conf[mid].mean()), float(conf[n - k:].mean()),
        float(conf[:k].mean() - conf[mid].mean()), float(conf[n - k:].mean() - conf[mid].mean()), corr,
    ]
    return np.asarray(feats, dtype=np.float64), core


# ---------------------------------------------------------------- natural offset, group G


def context_features(target_midi: np.ndarray, start_s: np.ndarray, end_s: np.ndarray, duration_s: np.ndarray) -> np.ndarray:
    """
    Group G for every note of one recording, in time order: previous/next note interval in
    semitones of target MIDI, neighbour duration, gap; missing neighbour -> 0 with has_* = 0.
    """
    m = np.asarray(target_midi, dtype=np.float64)
    st, en, du = (np.asarray(a, dtype=np.float64) for a in (start_s, end_s, duration_s))
    G = np.zeros((m.size, 10))
    G[1:, 0] = m[1:] - m[:-1]; G[1:, 1] = np.abs(G[1:, 0]); G[1:, 2] = du[:-1]; G[1:, 3] = st[1:] - en[:-1]; G[1:, 4] = 1  # noqa: E702
    G[:-1, 5] = m[1:] - m[:-1]; G[:-1, 6] = np.abs(G[:-1, 5]); G[:-1, 7] = du[1:]; G[:-1, 8] = st[1:] - en[:-1]; G[:-1, 9] = 1  # noqa: E702
    return G


# ---------------------------------------------------------------- gate


def gate_inputs(rf_pred: np.ndarray, natural_pred: np.ndarray, core: np.ndarray, X_natural: np.ndarray) -> np.ndarray:
    pred = np.column_stack([rf_pred, natural_pred, np.abs(rf_pred), np.abs(natural_pred), rf_pred - natural_pred,
                            np.abs(rf_pred - natural_pred), core, np.abs(core)])
    meta = X_natural[:, [NATURAL_COL[c] for c in GATE_META_FEATURES.values()]]
    X = np.column_stack([pred, meta])
    if X.shape[1] != len(GATE_FEATURES) or not np.all(np.isfinite(X)):
        raise RuntimeError("bad gate feature matrix")
    return X


# ---------------------------------------------------------------- per recording


def structurally_valid(cents: np.ndarray, conf: np.ndarray, midi: int, duration: float) -> bool:
    """The only note filter applied when the training data was built (build_axis2_ml_dataset.py)."""
    return (cents.size > 0 and cents.size == conf.size and bool(np.all(np.isfinite(cents)))
            and bool(np.all(np.isfinite(conf))) and bool(np.all((conf >= 0) & (conf <= 1)))
            and 0 <= midi <= 127 and np.isfinite(duration) and duration > 0)


def extract(notes: Sequence[Dict]) -> Dict[str, np.ndarray]:
    """
    Feature matrices for every note of one recording (canonical notes, time order).
    Context features are computed over ALL notes, as in training (where every note of the
    song's notes.npz was a neighbour); the model rows are then the structurally valid notes.
    """
    n = len(notes)
    midi = np.array([int(s["target_note"]) for s in notes], dtype=np.int64)
    st = np.array([float(s["start"]) for s in notes])
    en = np.array([float(s["end"]) for s in notes])
    du = np.array([float(s["duration_s"]) for s in notes])
    G = context_features(midi, st, en, du) if n else np.zeros((0, 10))
    valid = np.zeros(n, dtype=bool)
    Xr = np.full((n, len(RF_FEATURES)), np.nan)
    Xn = np.full((n, len(NATURAL_FEATURES)), np.nan)
    core = np.full(n, np.nan)
    for i, s in enumerate(notes):
        cents = np.asarray(s["cents"], dtype=np.float64)
        conf = np.asarray(s["confidence"], dtype=np.float64)
        if not structurally_valid(cents, conf, int(midi[i]), float(du[i])):
            continue
        valid[i] = True
        Xr[i] = rf_features(cents, conf, float(du[i]), int(midi[i]))
        f, core[i] = natural_contour_features(cents, conf, float(du[i]), int(midi[i]))
        Xn[i, :N_CONTOUR] = f
        Xn[i, N_CONTOUR:] = G[i]
    return {"valid": valid, "X_rf": Xr, "X_natural": Xn, "observed_core": core}


def feature_names() -> Dict[str, List[str]]:
    return {"rf": list(RF_FEATURES), "natural": list(NATURAL_FEATURES), "gate": list(GATE_FEATURES)}
