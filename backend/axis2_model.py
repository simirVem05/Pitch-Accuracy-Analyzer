"""
Axis 2 -- intonation. Loads the frozen Axis 2 V3 model and scores every note.

Loading (load_model):
  * artifacts come from AXIS2_MODEL_DIR, else <repo>/data/models/axis2_v3
  * every file is SHA-256-checked against axis2_model_config.json BEFORE it is deserialized;
    the two .joblib files are pickle, so an unverified file is never opened
  * the gate is a plain state dict loaded with torch.load(weights_only=True)
  * the loaded estimators are checked against the frozen configuration (class, parameters,
    feature counts, gate feature order)
  * loaded once per process and cached; a missing or mismatched artifact raises
    Axis2ModelUnavailable. There is no fallback scorer.

Inference (predict) reproduces ml/experiments/axis2_v3_final_test/final_test_evaluation.py:
  rf      = RF.predict(X_rf)
  natural = observed_core_median - HGB.predict(X_natural)
  w       = gate((gate_inputs - mean) / std)
  shift   = w * rf + (1 - w) * natural

What the output means. The model was trained on released vocals with a constant shift added
to every frame, and predicts that shift. Applied to a new recording it estimates how far the
note's pitch center sits from where a reference-quality rendition of that note would sit,
having learned which contour shapes (scoops, vibrato, expressive thirds) occur at zero shift
in released vocals. This is NOT the raw deviation from the 12-TET target
(`core_median_cents`), which is reported separately and is a different measurement.
Large shifts are under-predicted (validation slope 0.61) and unmodified released vocals read
~10 c on average (validation clean-note MAE 10.4 c), so the predicted deviation has a floor.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

import axis2_features as F

CONFIG_PATH = Path(__file__).resolve().parent / "axis2_model_config.json"
CONFIG: Dict[str, Any] = json.loads(CONFIG_PATH.read_text())
REPO = Path(__file__).resolve().parents[1]
MODEL_VERSION = CONFIG["model_version"]

INDEX_CAP_CENTS = 50.0          # see CONFIG["intonation_index"]
STATUS_SCORED = "SCORED"
STATUS_NO_NOTES = "NO_SCORABLE_NOTES"


class Axis2ModelUnavailable(RuntimeError):
    """The frozen model could not be loaded (missing, corrupt, or incompatible artifacts)."""


@dataclass(frozen=True)
class Axis2Model:
    rf: Any
    natural: Any
    gate: Any
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    model_dir: str
    versions: Dict[str, str]


def model_dir() -> Path:
    env = os.getenv(CONFIG["model_dir_env"])
    return Path(env).expanduser().resolve() if env else (REPO / CONFIG["default_model_dir"])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_artifacts(directory: Path) -> Dict[str, Path]:
    """Hash-check all three artifacts; returns their paths. Raises Axis2ModelUnavailable."""
    paths = {}
    for role, spec in CONFIG["artifacts"].items():
        p = directory / spec["file"]
        if not p.is_file():
            raise Axis2ModelUnavailable(
                f"Axis 2 model artifact '{spec['file']}' not found in {directory}. Provision the three frozen "
                f"files there or set {CONFIG['model_dir_env']}.")
        digest = _sha256(p)
        if digest != spec["sha256"]:
            raise Axis2ModelUnavailable(f"Axis 2 model artifact {p} has SHA-256 {digest}, expected {spec['sha256']}; refusing to load it.")
        paths[role] = p
    return paths


def _build_gate():
    import torch.nn as nn

    class Gate(nn.Module):
        """Identical module layout to ml/experiments/axis2_v2_dynamic_hybrid/dynamic_hybrid.py Gate('dynamic')."""

        def __init__(self, n_in: int):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(n_in, 16), nn.GELU(), nn.Linear(16, 8), nn.GELU(), nn.Linear(8, 1))

        def forward(self, x):
            import torch
            return torch.sigmoid(self.net(x)).squeeze(-1)

    return Gate(len(F.GATE_FEATURES)).double()


def _load(directory: Path) -> Axis2Model:
    paths = verify_artifacts(directory)
    import joblib
    import sklearn
    import torch

    need = CONFIG["required_versions"]["scikit_learn"]
    if sklearn.__version__ != need:
        raise Axis2ModelUnavailable(f"scikit-learn {sklearn.__version__} installed; the frozen estimators require {need}.")

    rf = joblib.load(paths["rf_model"])
    p = rf.get_params()
    if type(rf).__name__ != "RandomForestRegressor" or any(p[k] != v for k, v in CONFIG["rf"]["params"].items()) \
            or rf.n_features_in_ != len(F.RF_FEATURES) or len(rf.estimators_) != CONFIG["rf"]["params"]["n_estimators"]:
        raise Axis2ModelUnavailable("RF artifact does not match the frozen configuration")
    rf.set_params(n_jobs=CONFIG["rf"]["inference_n_jobs"])

    nat = joblib.load(paths["natural_model"])
    q = nat.get_params()
    if type(nat).__name__ != "HistGradientBoostingRegressor" or any(q[k] != v for k, v in CONFIG["natural"]["params"].items()) \
            or nat.n_features_in_ != len(F.NATURAL_FEATURES):
        raise Axis2ModelUnavailable("natural-offset artifact does not match the frozen configuration")

    ck = torch.load(paths["dynamic_gate"], weights_only=True, map_location="cpu")
    if list(ck.get("features", [])) != list(F.GATE_FEATURES):
        raise Axis2ModelUnavailable("gate checkpoint feature order differs from axis2_features.GATE_FEATURES")
    gate = _build_gate()
    gate.load_state_dict(ck["state_dict"])
    gate.eval()
    if sum(x.numel() for x in gate.parameters()) != CONFIG["gate"]["parameters"]:
        raise Axis2ModelUnavailable("gate parameter count differs from the frozen configuration")
    return Axis2Model(rf=rf, natural=nat, gate=gate,
                      scaler_mean=ck["scaler_mean"].numpy().astype(np.float64),
                      scaler_std=ck["scaler_std"].numpy().astype(np.float64),
                      model_dir=str(directory),
                      versions={"scikit_learn": sklearn.__version__, "torch": torch.__version__})


_CACHE: Dict[str, Axis2Model] = {}
_LOCK = threading.Lock()


def load_model(directory: Optional[Path] = None) -> Axis2Model:
    """Verified, cached model for `directory` (default model_dir())."""
    d = Path(directory) if directory is not None else model_dir()
    key = str(d)
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = _load(d)
        return _CACHE[key]


# ---------------------------------------------------------------- inference


def predict_matrices(model: Axis2Model, X_rf: np.ndarray, X_natural: np.ndarray, core: np.ndarray) -> Dict[str, np.ndarray]:
    """Frozen inference formula on prepared feature matrices (rows = notes)."""
    import torch

    if X_rf.shape[0] == 0:
        e = np.zeros(0)
        return {"rf": e, "natural": e, "gate_weight_rf": e, "predicted": e}
    if not (np.all(np.isfinite(X_rf)) and np.all(np.isfinite(X_natural)) and np.all(np.isfinite(core))):
        raise RuntimeError("non-finite Axis 2 features")
    rf_p = np.asarray(model.rf.predict(X_rf), dtype=np.float64)
    nat_p = core - np.asarray(model.natural.predict(X_natural), dtype=np.float64)
    G = F.gate_inputs(rf_p, nat_p, core, X_natural)
    with torch.no_grad():
        w = model.gate(torch.from_numpy(np.ascontiguousarray((G - model.scaler_mean) / model.scaler_std))).numpy().astype(np.float64)
    if not np.all(np.isfinite(w)) or w.min() < 0 or w.max() > 1:
        raise RuntimeError("gate produced weights outside [0, 1]")
    return {"rf": rf_p, "natural": nat_p, "gate_weight_rf": w, "predicted": w * rf_p + (1 - w) * nat_p, "gate_inputs": G}


def intonation_index_from_deviation(abs_dev: np.ndarray | float) -> np.ndarray | float:
    """Provisional per-note index (see CONFIG['intonation_index']): monotonic, 1 at 0 c, 0 at >= 50 c."""
    return 1.0 - np.minimum(np.asarray(abs_dev, dtype=float), INDEX_CAP_CENTS) / INDEX_CAP_CENTS


def _wmean(v: np.ndarray, w: np.ndarray) -> Optional[float]:
    return float(np.sum(v * w) / np.sum(w)) if v.size and np.sum(w) > 0 else None


def score_notes(notes: Sequence[Dict], model: Axis2Model, *, tuning_source: str, include_debug: bool = False) -> Dict[str, Any]:
    """
    Axis 2 for one recording. Returns {"summary", "notes", "debug"?}. Per-note lists follow
    `notes` order. Independent of Axis 1: reads only the vocal notes.
    """
    feats = F.extract(notes)
    valid = feats["valid"]
    n = len(notes)
    pred = np.full(n, np.nan)
    rf_p = np.full(n, np.nan)
    nat_p = np.full(n, np.nan)
    w = np.full(n, np.nan)
    G = None
    if valid.any():
        out = predict_matrices(model, feats["X_rf"][valid], feats["X_natural"][valid], feats["observed_core"][valid])
        pred[valid], rf_p[valid], nat_p[valid], w[valid] = out["predicted"], out["rf"], out["natural"], out["gate_weight_rf"]
        G = out.get("gate_inputs")

    rng = CONFIG["training_ranges_train_split_clean_notes"]
    dur = np.array([float(s["duration_s"]) for s in notes])
    frames = np.array([int(s["n_voiced_frames"]) for s in notes])
    midi = np.array([int(s["target_note"]) for s in notes])
    raw_core = np.array([float(s["core_median_cents"]) for s in notes])

    song_warnings: List[str] = []
    if tuning_source != "accompaniment":
        song_warnings.append("TUNING_FALLBACK_A440: no trusted accompaniment, so targets are on the A440 grid; every training "
                             "note was measured against its accompaniment's tuning")

    per_note: List[Dict[str, Any]] = []
    for i in range(n):
        flags = []
        if not (rng["duration_s"][0] <= dur[i] <= rng["duration_s"][1]):
            flags.append("DURATION_OUTSIDE_TRAINING_RANGE")
        if not (rng["frame_count"][0] <= frames[i] <= rng["frame_count"][1]):
            flags.append("FRAME_COUNT_OUTSIDE_TRAINING_RANGE")
        if not (rng["target_midi"][0] <= midi[i] <= rng["target_midi"][1]):
            flags.append("PITCH_OUTSIDE_TRAINING_RANGE")
        ok = bool(valid[i])
        per_note.append({
            "scored": ok,
            "predicted_deviation_cents": float(pred[i]) if ok else None,
            "predicted_abs_deviation_cents": float(abs(pred[i])) if ok else None,
            "intonation_index": float(intonation_index_from_deviation(abs(pred[i]))) if ok else None,
            "applicability_flags": flags,
        })

    s_dur = dur[valid]
    a = np.abs(pred[valid])
    summary: Dict[str, Any] = {
        "status": STATUS_SCORED if valid.any() else STATUS_NO_NOTES,
        "model_version": MODEL_VERSION,
        "notes_total": n,
        "notes_scored": int(valid.sum()),
        "scored_note_coverage": float(s_dur.sum() / dur.sum()) if dur.sum() > 0 else None,
        "mean_absolute_predicted_deviation_cents": _wmean(a, s_dur),
        "median_absolute_predicted_deviation_cents": float(np.median(a)) if a.size else None,
        "mean_signed_predicted_deviation_cents": _wmean(pred[valid], s_dur),
        "deviation_distribution": None if not a.size else {
            "percentiles_abs_unweighted": {f"p{q}": float(np.percentile(a, q)) for q in (10, 25, 50, 75, 90)},
            "note_time_share_abs": {
                "le_10_cents": float(s_dur[a <= 10].sum() / s_dur.sum()),
                "10_to_25_cents": float(s_dur[(a > 10) & (a <= 25)].sum() / s_dur.sum()),
                "25_to_50_cents": float(s_dur[(a > 25) & (a <= 50)].sum() / s_dur.sum()),
                "gt_50_cents": float(s_dur[a > 50].sum() / s_dur.sum()),
            },
        },
        "intonation_index": _wmean(intonation_index_from_deviation(a), s_dur),
        "intonation_index_status": CONFIG["intonation_index"]["status"],
        "intonation_index_definition": CONFIG["intonation_index"]["per_note"] + "; " + CONFIG["intonation_index"]["song"],
        "raw_target_deviation": {
            "description": "core-median cents from the tuning-corrected 12-TET target; a different measurement from the model's prediction",
            "mean_abs_cents_duration_weighted": _wmean(np.abs(raw_core), dur) if n else None,
            "median_abs_cents": float(np.median(np.abs(raw_core))) if n else None,
        },
        "model_reference": {
            "validation_clean_note_mae_cents": CONFIG["validation_reference"]["clean_note_mae_cents"],
            "validation_mae_cents": CONFIG["validation_reference"]["mae_cents"],
            "note": CONFIG["validation_reference"]["note"],
        },
        "mean_gate_weight_rf": float(np.mean(w[valid])) if valid.any() else None,
        "applicability_warnings": song_warnings,
        "notes_with_applicability_flags": int(sum(1 for x in per_note if x["applicability_flags"])),
    }
    result: Dict[str, Any] = {"summary": summary, "notes": per_note}
    if include_debug:
        result["debug"] = {
            "feature_names": F.feature_names(),
            "per_note": [None if not valid[i] else {
                "rf_prediction": float(rf_p[i]), "natural_prediction": float(nat_p[i]), "gate_weight_rf": float(w[i]),
                "observed_core_median": float(feats["observed_core"][i]),
                "rf_features": feats["X_rf"][i].tolist(), "natural_features": feats["X_natural"][i].tolist(),
            } for i in range(n)],
        }
    return result
