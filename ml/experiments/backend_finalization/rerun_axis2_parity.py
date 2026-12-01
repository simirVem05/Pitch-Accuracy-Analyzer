# Verbatim copy of ml/experiments/backend_consolidation/axis2_parity.py (2026-11-29), re-run after the backend
# finalization; only the output path differs so the historical record is not overwritten.
#!/usr/bin/env python3
"""
Axis 2 integration parity: backend/axis2_features.py + backend/axis2_model.py against the frozen
research implementation, on NON-TEST data only (the sealed test split is consumed and is never
opened: test rows are never featurized and no test song's files are read).

  A. stored-example parity (axis2_v3 validation split, 18,700 examples, all 5 variants):
     all 24 RF features, all 71 natural features (61 contour + 10 context), observed core
     medians and all 20 gate inputs vs ridge_baseline / natural_offset_feature_experiment /
     dynamic_hybrid; expert predictions, gate weights and final predictions vs (i) the frozen
     inference formula run live with the frozen modules and (ii) the archived validation
     prediction CSV written when the model was selected (6 decimals); validation MAE/RMSE vs
     the stored selection record.
  B. live-path parity (validation songs + 5 train songs): the stored full CREPE track in
     harmony.npz -> backend note_segmentation.segment_notes -> axis2_features.extract, compared
     with the frozen featurization of the clean training/validation examples of the same notes.

  python ml/experiments/backend_consolidation/axis2_parity.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True   # importing frozen research modules must not write __pycache__ into them

import csv  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore", message=r".*encountered in matmul")
REPO = Path(__file__).resolve().parents[3]
for p in ("backend", "ml/baselines", "ml/experiments/axis2_v2_natural_offset", "ml/experiments/axis2_v2_hybrid",
          "ml/experiments/axis2_v2_dynamic_hybrid"):
    sys.path.insert(0, str(REPO / p))

import axis2_features as F  # noqa: E402
import axis2_model as M  # noqa: E402
from note_segmentation import segment_notes  # noqa: E402
import ridge_baseline as RB  # noqa: E402
import natural_offset_feature_experiment as NAT  # noqa: E402
import dynamic_hybrid as DH  # noqa: E402

DS = REPO / "data" / "ml_dataset" / "axis2_v3"
MAIN = REPO / "data" / "main_data"
CSV = REPO / "data" / "experiment_archives" / "experiments" / "axis2_v3_rf_compression" / "validation_predictions.csv"
SELECTION = REPO / "ml" / "experiments" / "axis2_v3_rf_compression" / "selected_dynamic_hybrid_results.json"
OUT = Path(__file__).resolve().parent / "results" / "axis2_parity_rerun.json"


def maxabs(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def main() -> int:
    z = np.load(DS / "examples.npz", allow_pickle=False)
    keys = ("song_index", "source_note_index", "variant_index", "split_index", "target_midi", "duration_s", "contour_offsets",
            "cents_flat", "confidence_flat", "song_ids", "song_split_index", "split_names", "variant_names", "injected_shift_cents")
    D = {k: np.asarray(z[k]) for k in keys}
    z.close()
    split_code = {str(s): i for i, s in enumerate(D["split_names"])}
    clean_code = [str(v) for v in D["variant_names"]].index("clean")
    test_songs = {str(D["song_ids"][s]) for s in range(D["song_ids"].size) if D["song_split_index"][s] == split_code["test"]}
    opened = set()

    def ctx_for(song, cache):
        if song in test_songs:
            raise RuntimeError("attempted to read a test song")
        opened.add(song)
        return NAT.context_features(song, cache)

    off, cents, conf = D["contour_offsets"].astype(np.int64), D["cents_flat"], D["confidence_flat"]
    dur, midi = D["duration_s"], D["target_midi"]
    va = np.flatnonzero(D["split_index"] == split_code["validation"])
    model = M.load_model()

    # ---------------- A. stored-example parity
    Xr_ref = RB.build_matrix(cents, conf, off, dur, midi, va)
    Xn_ref, core_ref = np.empty((va.size, 71)), np.empty(va.size)
    Xr_new, Xn_new, core_new = np.empty_like(Xr_ref), np.empty((va.size, 71)), np.empty(va.size)
    ctx_ref, ctx_new, cache = {}, {}, {}
    for r, i in enumerate(va):
        a, b = int(off[i]), int(off[i + 1])
        s = str(D["song_ids"][D["song_index"][i]])
        if s not in ctx_ref:
            ctx_ref[s] = ctx_for(s, cache)
            n = cache[s]
            ctx_new[s] = F.context_features(n["target_midi_note"], n["start_time_s"], n["end_time_s"], n["duration_s"])
        f, core_ref[r] = NAT.contour_features(cents[a:b], conf[a:b], float(dur[i]), int(midi[i]))
        Xn_ref[r, :f.size], Xn_ref[r, f.size:] = f, ctx_ref[s][int(D["source_note_index"][i])]
        Xr_new[r] = F.rf_features(cents[a:b], conf[a:b], float(dur[i]), int(midi[i]))
        g, core_new[r] = F.natural_contour_features(cents[a:b], conf[a:b], float(dur[i]), int(midi[i]))
        Xn_new[r, :g.size], Xn_new[r, g.size:] = g, ctx_new[s][int(D["source_note_index"][i])]

    names_ok = (list(F.RF_FEATURES) == list(RB.FEATURES) and list(F.NATURAL_FEATURES) == list(NAT.ALL_NAMES)
                and [x.replace("rf", "ridge") for x in F.GATE_FEATURES] == list(DH.GATE_FEATURES))
    rf_ref = model.rf.predict(Xr_ref)
    nat_ref = core_ref - model.natural.predict(Xn_ref)
    Gref = DH.gate_inputs(rf_ref, nat_ref, core_ref, Xn_ref)
    w_ref = DH.apply_gate(model.gate, {"mean": model.scaler_mean, "std": model.scaler_std}, Gref)
    final_ref = w_ref * rf_ref + (1 - w_ref) * nat_ref
    P = M.predict_matrices(model, Xr_new, Xn_new, core_new)

    y = D["injected_shift_cents"][va].astype(float)
    err = P["predicted"] - y
    sel = json.loads(SELECTION.read_text())["validation"]["overall"]
    # archived CSV (6 decimals)
    rows = {}
    with open(CSV) as fh:
        for row in csv.DictReader(fh):
            rows[(row["song_id"], int(row["source_note_index"]), row["variant"])] = row
    vnames = [str(v) for v in D["variant_names"]]
    order = [rows[(str(D["song_ids"][D["song_index"][i]]), int(D["source_note_index"][i]), vnames[int(D["variant_index"][i])])] for i in va]
    csv_cols = {"rf": "rf50_prediction", "natural": "natural_prediction", "predicted": "dynamic50_prediction", "gate_weight_rf": "dynamic50_rf_weight"}
    csv_diff = {k: maxabs(P[k], [float(r[c]) for r in order]) for k, c in csv_cols.items()}
    clean = D["variant_index"][va] == clean_code
    A = {
        "examples": int(va.size), "feature_names_identical": names_ok,
        "rf_features_max_abs_diff": maxabs(Xr_new, Xr_ref), "rf_features_bitwise_identical": bool(np.array_equal(Xr_new, Xr_ref)),
        "natural_features_max_abs_diff": maxabs(Xn_new, Xn_ref), "natural_features_bitwise_identical": bool(np.array_equal(Xn_new, Xn_ref)),
        "context_features_bitwise_identical": bool(np.array_equal(Xn_new[:, 61:], Xn_ref[:, 61:])),
        "observed_core_bitwise_identical": bool(np.array_equal(core_new, core_ref)),
        "gate_inputs_max_abs_diff": maxabs(P["gate_inputs"], Gref),
        "vs_frozen_formula_max_abs_diff": {"rf": maxabs(P["rf"], rf_ref), "natural": maxabs(P["natural"], nat_ref),
                                            "gate_weight_rf": maxabs(P["gate_weight_rf"], w_ref), "final": maxabs(P["predicted"], final_ref)},
        "vs_archived_csv_max_abs_diff": csv_diff, "archived_csv_rounding": 5e-7,
        "validation_mae": float(np.mean(np.abs(err))), "validation_rmse": float(np.sqrt(np.mean(err ** 2))),
        "stored_validation_mae": sel["mae"], "stored_validation_rmse": sel["rmse"],
        "mae_abs_diff": abs(float(np.mean(np.abs(err))) - sel["mae"]),
        "clean_note_mean_abs_prediction": float(np.mean(np.abs(P["predicted"][clean]))),
        "clean_note_median_abs_prediction": float(np.median(np.abs(P["predicted"][clean]))),
    }

    # ---------------- B. live path from the saved CREPE track
    val_songs = sorted({str(D["song_ids"][D["song_index"][i]]) for i in va})
    tr = np.flatnonzero(D["split_index"] == split_code["train"])
    train_songs = sorted({str(D["song_ids"][D["song_index"][i]]) for i in tr})[:5]
    live = []
    for song in val_songs + train_songs:
        if song in test_songs:
            raise RuntimeError("attempted to read a test song")
        with np.load(MAIN / song / "harmony.npz", allow_pickle=False) as h:
            t, f0, cf = (np.asarray(h[k], np.float64) for k in ("vocal_frame_times_s", "vocal_f0_hz", "vocal_crepe_confidence"))
            tuning = float(h["tuning_offset_semitones"])
        notes = segment_notes(t, f0, tuning, confidence=cf)
        ex = F.extract(notes)
        si = int(np.flatnonzero(D["song_ids"] == song)[0])
        rows_i = np.flatnonzero((D["song_index"] == si) & (D["variant_index"] == clean_code))
        src = D["source_note_index"][rows_i]
        Xr_s = RB.build_matrix(cents, conf, off, dur, midi, rows_i)
        cache_s = {}
        G_s = ctx_for(song, cache_s)
        Xn_s = np.empty((rows_i.size, 71))
        for r, i in enumerate(rows_i):
            a, b = int(off[i]), int(off[i + 1])
            f, _ = NAT.contour_features(cents[a:b], conf[a:b], float(dur[i]), int(midi[i]))
            Xn_s[r, :61], Xn_s[r, 61:] = f, G_s[int(D["source_note_index"][i])]
        live.append({"song": song, "split": "validation" if song in val_songs else "train", "notes_live": len(notes),
                     "clean_examples": int(rows_i.size), "all_live_notes_valid": bool(ex["valid"].all()),
                     "rf_features_bitwise_identical": bool(np.array_equal(ex["X_rf"][src], Xr_s)),
                     "natural_features_bitwise_identical": bool(np.array_equal(ex["X_natural"][src], Xn_s)),
                     "rf_max_abs_diff": maxabs(ex["X_rf"][src], Xr_s), "natural_max_abs_diff": maxabs(ex["X_natural"][src], Xn_s)})
    out = {"test_songs_opened": len(opened & test_songs), "model_dir": model.model_dir, "versions": model.versions,
           "A_stored_examples_validation": A, "B_live_path": live,
           "passed": bool(A["feature_names_identical"] and A["rf_features_bitwise_identical"] and A["natural_features_bitwise_identical"]
                          and max(A["vs_frozen_formula_max_abs_diff"].values()) < 1e-9 and max(csv_diff.values()) <= 5.1e-7
                          and A["mae_abs_diff"] < 1e-9 and all(r["rf_features_bitwise_identical"] and r["natural_features_bitwise_identical"]
                                                               and r["all_live_notes_valid"] for r in live)
                          and len(opened & test_songs) == 0)}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
