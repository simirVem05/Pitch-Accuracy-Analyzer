"""Axis 2: model loading integrity, feature/inference parity with the frozen research code, index."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True   # the parity tests import frozen research modules; keep __pycache__ out of them

import csv  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore", message=r".*encountered in matmul")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

import axis2_features as F  # noqa: E402
import axis2_model as M  # noqa: E402

MODELS_PRESENT = all((M.model_dir() / a["file"]).is_file() for a in M.CONFIG["artifacts"].values())
DS = REPO / "data" / "ml_dataset" / "axis2_v3" / "examples.npz"
CSV = REPO / "data" / "experiment_archives" / "experiments" / "axis2_v3_rf_compression" / "validation_predictions.csv"
RESEARCH_PRESENT = DS.exists() and CSV.exists() and (REPO / "data" / "main_data").exists()


def note(cents, conf=None, start=0.0, midi=60):
    cents = np.asarray(cents, float)
    conf = np.full(cents.size, 0.9) if conf is None else np.asarray(conf, float)
    return {"target_note": midi, "start": start, "end": start + 0.02 * (cents.size - 1), "duration_s": 0.02 * (cents.size - 1),
            "n_voiced_frames": cents.size, "core_median_cents": float(np.median(cents)), "cents": cents, "confidence": conf}


class TestIndex(unittest.TestCase):
    def test_monotonic_and_anchored(self):
        d = np.array([0.0, 5.0, 10.0, 25.0, 49.9, 50.0, 80.0])
        v = M.intonation_index_from_deviation(d)
        self.assertEqual(v[0], 1.0)
        self.assertTrue(np.all(np.diff(v) <= 0))
        self.assertEqual(v[-1], 0.0)
        self.assertEqual(v[-2], 0.0)
        self.assertAlmostEqual(v[3], 0.5)


class TestFeatures(unittest.TestCase):
    def test_shapes_and_names(self):
        self.assertEqual(len(F.RF_FEATURES), 24)
        self.assertEqual(len(F.NATURAL_FEATURES), 71)
        self.assertEqual(len(F.GATE_FEATURES), 20)
        notes = [note(np.linspace(-10, 10, 30)), note(np.zeros(5), start=1.0, midi=64)]
        ex = F.extract(notes)
        self.assertTrue(ex["valid"].all())
        self.assertEqual(ex["X_rf"].shape, (2, 24))
        self.assertEqual(ex["X_natural"].shape, (2, 71))
        # context: note 1 follows note 0 by a 4-semitone interval
        self.assertEqual(ex["X_natural"][1, F.NATURAL_COL["interval_in"]], 4.0)
        self.assertEqual(ex["X_natural"][0, F.NATURAL_COL["has_previous"]], 0.0)

    def test_shift_invariance_of_natural_contour_features(self):
        rng = np.random.default_rng(0)
        c = rng.normal(0, 8, 40)
        conf = rng.uniform(0.6, 1, 40)
        a, ca = F.natural_contour_features(c, conf, 0.8, 62)
        b, cb = F.natural_contour_features(c + 17.0, conf, 0.8, 62)
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(cb - ca, 17.0)

    def test_structurally_invalid_note_unscored(self):
        n = note(np.array([1.0, np.nan, 2.0]))
        self.assertFalse(F.extract([n])["valid"][0])


class TestLoading(unittest.TestCase):
    def test_missing_artifacts_raise(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(M.Axis2ModelUnavailable) as cm:
                M.load_model(Path(d))
            self.assertIn("not found", str(cm.exception))

    @unittest.skipUnless(MODELS_PRESENT, "frozen Axis 2 model files not provisioned")
    def test_tampered_artifact_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as d:
            for a in M.CONFIG["artifacts"].values():
                shutil.copy(M.model_dir() / a["file"], Path(d) / a["file"])
            p = Path(d) / M.CONFIG["artifacts"]["rf_model"]["file"]
            with open(p, "ab") as fh:
                fh.write(b"\0")
            with self.assertRaises(M.Axis2ModelUnavailable) as cm:
                M.verify_artifacts(Path(d))
            self.assertIn("SHA-256", str(cm.exception))

    @unittest.skipUnless(MODELS_PRESENT, "frozen Axis 2 model files not provisioned")
    def test_load_verified_and_cached(self):
        m1 = M.load_model()
        m2 = M.load_model()
        self.assertIs(m1, m2)
        self.assertEqual(len(m1.rf.estimators_), 50)
        self.assertEqual(m1.rf.n_features_in_, 24)
        self.assertEqual(m1.natural.n_features_in_, 71)
        self.assertEqual(sum(p.numel() for p in m1.gate.parameters()), 481)

    @unittest.skipUnless(MODELS_PRESENT, "frozen Axis 2 model files not provisioned")
    def test_env_override(self):
        old = os.environ.get("AXIS2_MODEL_DIR")
        try:
            os.environ["AXIS2_MODEL_DIR"] = "/nonexistent/axis2"
            self.assertEqual(M.model_dir(), Path("/nonexistent/axis2"))
            with self.assertRaises(M.Axis2ModelUnavailable):
                M.load_model()
        finally:
            if old is None:
                os.environ.pop("AXIS2_MODEL_DIR", None)
            else:
                os.environ["AXIS2_MODEL_DIR"] = old


@unittest.skipUnless(MODELS_PRESENT and RESEARCH_PRESENT, "model files or research data not present")
class TestResearchParity(unittest.TestCase):
    """Sample of the full check in ml/experiments/backend_consolidation/axis2_parity.py (validation split only)."""

    @classmethod
    def setUpClass(cls):
        for p in ("ml/baselines", "ml/experiments/axis2_v2_natural_offset"):
            sys.path.insert(0, str(REPO / p))
        import natural_offset_feature_experiment as NAT
        import ridge_baseline as RB
        cls.NAT, cls.RB = NAT, RB
        z = np.load(DS, allow_pickle=False)
        keys = ("song_index", "source_note_index", "variant_index", "split_index", "target_midi", "duration_s",
                "contour_offsets", "cents_flat", "confidence_flat", "song_ids", "split_names", "variant_names")
        cls.D = {k: np.asarray(z[k]) for k in keys}
        z.close()
        split = [str(s) for s in cls.D["split_names"]].index("validation")
        cls.idx = np.flatnonzero(cls.D["split_index"] == split)[::97]          # ~190 validation examples
        cls.model = M.load_model()

    def test_features_and_predictions(self):
        D, NAT, RB = self.D, self.NAT, self.RB
        off, cents, conf = D["contour_offsets"], D["cents_flat"], D["confidence_flat"]
        Xr_ref = RB.build_matrix(cents, conf, off, D["duration_s"], D["target_midi"], self.idx)
        Xr, Xn, core, cache, ctx = [], [], [], {}, {}
        Xn_ref = []
        for i in self.idx:
            a, b = int(off[i]), int(off[i + 1])
            s = str(D["song_ids"][D["song_index"][i]])
            if s not in ctx:
                ref_ctx = NAT.context_features(s, cache)
                n = cache[s]
                ctx[s] = (ref_ctx, F.context_features(n["target_midi_note"], n["start_time_s"], n["end_time_s"], n["duration_s"]))
            j = int(D["source_note_index"][i])
            fr, _ = NAT.contour_features(cents[a:b], conf[a:b], float(D["duration_s"][i]), int(D["target_midi"][i]))
            fn, cn = F.natural_contour_features(cents[a:b], conf[a:b], float(D["duration_s"][i]), int(D["target_midi"][i]))
            Xn_ref.append(np.concatenate([fr, ctx[s][0][j]]))
            Xn.append(np.concatenate([fn, ctx[s][1][j]]))
            Xr.append(F.rf_features(cents[a:b], conf[a:b], float(D["duration_s"][i]), int(D["target_midi"][i])))
            core.append(cn)
        Xr, Xn, core = np.array(Xr), np.array(Xn), np.array(core)
        np.testing.assert_array_equal(Xr, Xr_ref)
        np.testing.assert_array_equal(Xn, np.array(Xn_ref))
        P = M.predict_matrices(self.model, Xr, Xn, core)
        rows = {}
        with open(CSV) as fh:
            for r in csv.DictReader(fh):
                rows[(r["song_id"], int(r["source_note_index"]), r["variant"])] = r
        vn = [str(v) for v in D["variant_names"]]
        ref = np.array([[float(rows[(str(D["song_ids"][D["song_index"][i]]), int(D["source_note_index"][i]), vn[int(D["variant_index"][i])])][c])
                         for c in ("rf50_prediction", "natural_prediction", "dynamic50_rf_weight", "dynamic50_prediction")] for i in self.idx])
        got = np.column_stack([P["rf"], P["natural"], P["gate_weight_rf"], P["predicted"]])
        self.assertLessEqual(float(np.max(np.abs(got - ref))), 5.1e-7)     # CSV holds 6 decimals


if __name__ == "__main__":
    unittest.main()
