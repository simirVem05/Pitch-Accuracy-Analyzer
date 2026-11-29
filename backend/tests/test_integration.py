"""
End-to-end pipeline and API on synthetic stems: Demucs and CREPE are replaced (tests/synthetic.py),
the report is stubbed, and everything else -- harmony, guard, segmentation, Axis 1, the frozen
Axis 2 model, the response -- is production code. Needs the three model files.
"""

from __future__ import annotations

import io
import json
import sys
import unittest
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=r".*encountered in matmul")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import axis2_model as M  # noqa: E402
import main  # noqa: E402
import reporting  # noqa: E402
import synthetic as SYN  # noqa: E402

MODELS_PRESENT = all((M.model_dir() / a["file"]).is_file() for a in M.CONFIG["artifacts"].values())
TOP_KEYS = {"schema_version", "axis1", "axis2", "audio_diagnostics", "notes", "visualizations", "report"}


def run(**kw):
    diagnostics = kw.pop("include_diagnostics", False)
    saved = SYN.patch_backend(main, **kw)
    try:
        return main.run_analysis("x.wav", with_report=True, include_diagnostics=diagnostics)
    finally:
        SYN.unpatch(saved)


@unittest.skipUnless(MODELS_PRESENT, "frozen Axis 2 model files not provisioned")
class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = run()

    def test_schema(self):
        r = self.base
        self.assertEqual(set(r), TOP_KEYS)
        self.assertEqual(r["schema_version"], main.SCHEMA_VERSION)
        json.loads(json.dumps(r, allow_nan=False))
        for k in ("harmonic_fit_index", "context_adjusted_index", "rule_uncertainty_band", "chord_identity_uncertainty",
                  "evidence_distribution", "scored_note_coverage", "status", "method"):
            self.assertIn(k, r["axis1"])
        for k in ("intonation_index", "intonation_index_status", "mean_absolute_predicted_deviation_cents",
                  "median_absolute_predicted_deviation_cents", "scored_note_coverage", "model_version", "status",
                  "raw_target_deviation"):
            self.assertIn(k, r["axis2"])
        for k in ("voiced_coverage", "tempo_bpm", "tuning_offset_cents", "tuning_source", "accompaniment", "beats", "notes_detected"):
            self.assertIn(k, r["audio_diagnostics"])
        self.assertEqual(r["report"], "REPORT")
        self.assertNotIn("diagnostics", r)
        for legacy in ("key_compliance", "intonation_accuracy", "graph_points", "metrics", "axis1_chord_v1", "harmonic_reference"):
            self.assertNotIn(legacy, json.dumps(list(r)) + json.dumps(list(r["axis1"])) + json.dumps(list(r["axis2"])))

    def test_notes_share_ids_across_axes(self):
        notes = self.base["notes"]
        self.assertEqual(len(notes), len(SYN.MELODY))
        self.assertEqual([n["id"] for n in notes], list(range(len(notes))))
        self.assertEqual([n["target_midi"] for n in notes], [m for _a, _b, m in SYN.MELODY])
        for n in notes:
            self.assertIn("harmonic_fit", n["axis1"])
            self.assertIn("predicted_deviation_cents", n["axis2"])
            self.assertTrue(n["axis2"]["scored"])
            self.assertAlmostEqual(n["axis2"]["predicted_abs_deviation_cents"], abs(n["axis2"]["predicted_deviation_cents"]))

    def test_chord_tone_melody_scores_high(self):
        a1 = self.base["axis1"]
        self.assertEqual(a1["status"], "SCORED")
        self.assertGreater(a1["harmonic_fit_index"], 0.8)
        self.assertEqual(self.base["audio_diagnostics"]["accompaniment"]["status"], "PRESENT")

    def test_axes_are_independent(self):
        # Moving the vocal by 30 c changes Axis 2 and leaves every Axis 1 note score unchanged.
        sharp = run(cents=30.0)
        self.assertEqual([n["axis1"]["harmonic_fit"] for n in sharp["notes"]], [n["axis1"]["harmonic_fit"] for n in self.base["notes"]])
        self.assertNotEqual(sharp["axis2"]["mean_absolute_predicted_deviation_cents"], self.base["axis2"]["mean_absolute_predicted_deviation_cents"])
        # The only designed path from the accompaniment into Axis 2 is the tuning reference (it sets
        # the note targets). With the tuning held fixed, changing the chords changes Axis 1 and
        # leaves Axis 2 bit-identical.
        import harmony
        saved = [(harmony, "estimate_tuning_semitones", harmony.estimate_tuning_semitones)]
        harmony.estimate_tuning_semitones = lambda y, sr: 0.0
        try:
            same = run()
            other = run(chords=[(0.0, 12.0, (1, 5, 8))])      # C#/Db major under a C-major melody
        finally:
            SYN.unpatch(saved)
        self.assertEqual([n["axis2"] for n in other["notes"]], [n["axis2"] for n in same["notes"]])
        self.assertEqual(other["axis2"], same["axis2"])
        self.assertLess(other["axis1"]["harmonic_fit_index"], same["axis1"]["harmonic_fit_index"] - 0.3)
        # Never combined.
        for r in (self.base, sharp, other):
            self.assertFalse(any(k in r for k in ("overall", "overall_score", "combined_score")))

    def test_quiet_accompaniment_trusted(self):
        r = run(level_db=-30.0)
        self.assertEqual(r["audio_diagnostics"]["accompaniment"]["status"], "PRESENT_QUIET")
        self.assertIsNotNone(r["axis1"]["harmonic_fit_index"])

    def test_a_cappella_axis1_unmeasured_axis2_on_a440(self):
        r = run(accompaniment=False)
        ad = r["audio_diagnostics"]
        self.assertFalse(ad["accompaniment"]["trusted"])
        self.assertIn(ad["accompaniment"]["status"], ("ABSENT", "RESIDUE_ONLY"))
        self.assertEqual(ad["tuning_source"], "fallback_a440_no_trusted_accompaniment")
        self.assertEqual(ad["tuning_offset_cents"], 0.0)
        self.assertIsNone(r["axis1"]["harmonic_fit_index"])               # unmeasured -> null, never 0
        self.assertEqual(r["axis1"]["status"], "NO_HARMONIC_REFERENCE")
        self.assertTrue(all(n["axis1"]["harmonic_fit"] is None for n in r["notes"]))
        self.assertEqual(r["axis2"]["status"], "SCORED")
        self.assertTrue(any("TUNING_FALLBACK_A440" in w for w in r["axis2"]["applicability_warnings"]))
        json.dumps(r, allow_nan=False)
        p = reporting.build_report_prompt(r)
        self.assertIn("HARMONIC FIT - NOT MEASURED", p)
        self.assertIn("standard A440", p)

    def test_no_vocals_raises_value_error(self):
        with self.assertRaises(ValueError):
            run(melody=())

    def test_diagnostics_on_request(self):
        r = run(include_diagnostics=True)
        d = r["diagnostics"]
        self.assertEqual(len(d["axis1_note_hypotheses"]), len(r["notes"]))
        self.assertTrue(d["chord_timeline"])
        self.assertEqual(len(d["axis2"]["per_note"][0]["rf_features"]), 24)
        self.assertEqual(len(d["axis2"]["per_note"][0]["natural_features"]), 71)
        json.dumps(r, allow_nan=False)

    def test_report_prompt_is_numeric_and_honest(self):
        p = reporting.build_report_prompt(self.base)
        self.assertIn("NOT a percentage", p)
        self.assertIn("never average or combine", p)
        self.assertIn("different", p)            # model estimate vs raw deviation distinguished
        self.assertNotIn("x.wav", p)

    def test_visualizations(self):
        v = self.base["visualizations"]
        self.assertGreater(len(v["intonation_timeline"]), len(self.base["notes"]))
        self.assertTrue(any(p[1] is None for p in v["intonation_timeline"]))   # pen lifts across rests


class TestModelMissing(unittest.TestCase):
    def test_run_analysis_fails_before_separation(self):
        called = []
        saved = [(main, "separate", main.separate), (main, "load_model", main.load_model)]

        def missing():
            raise M.Axis2ModelUnavailable("missing")

        main.separate = lambda p: called.append(p)
        main.load_model = missing
        try:
            with self.assertRaises(M.Axis2ModelUnavailable):
                main.run_analysis("x.wav", with_report=False)
        finally:
            SYN.unpatch(saved)
        self.assertEqual(called, [])


@unittest.skipUnless(MODELS_PRESENT, "frozen Axis 2 model files not provisioned")
class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        import api
        cls.api = api
        cls._saved = SYN.patch_backend(main, accompaniment=True, report="REPORT")
        cls.client_cm = TestClient(api.app)
        cls.client = cls.client_cm.__enter__()          # runs the lifespan (model load)

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)
        SYN.unpatch(cls._saved)

    def post(self, name="song.wav", content=b"RIFF0000WAVE", **data):
        return self.client.post("/analyze", files={"file": (name, io.BytesIO(content), "audio/wav")}, data=data)

    def test_ok_schema(self):
        r = self.post()
        self.assertEqual(r.status_code, 200, r.text)
        body = json.loads(r.text)                          # strict JSON
        self.assertEqual(set(body), TOP_KEYS | {"diagnostics"})
        self.assertIsNone(body["diagnostics"])
        self.assertEqual(body["report"], "REPORT")
        r2 = self.post(diagnostics="true")
        self.assertIsNotNone(r2.json()["diagnostics"])

    def test_validation(self):
        self.assertEqual(self.post(name="song.txt").status_code, 415)
        self.assertEqual(self.post(content=b"").status_code, 400)
        old = self.api.MAX_UPLOAD_BYTES
        try:
            self.api.MAX_UPLOAD_BYTES = 4
            self.assertEqual(self.post().status_code, 413)
        finally:
            self.api.MAX_UPLOAD_BYTES = old
        # retired parameter is not a mode switch any more: ignored, not honoured
        self.assertEqual(self.post(axis1_method="legacy").status_code, 200)

    def test_invalid_audio_and_no_vocals_are_422(self):
        saved = [(main, "separate", main.separate)]

        def bad(path):
            raise ValueError("The uploaded file could not be decoded as audio.")

        main.separate = bad
        try:
            r = self.post()
        finally:
            SYN.unpatch(saved)
        self.assertEqual(r.status_code, 422)
        self.assertIn("could not be decoded", r.json()["detail"])
        saved = [(main, "detect_pitch", main.detect_pitch)]
        main.detect_pitch = lambda y, sr: SYN.make_pitch_track(melody=())
        try:
            r = self.post()
        finally:
            SYN.unpatch(saved)
        self.assertEqual(r.status_code, 422)

    def test_model_unavailable_is_503(self):
        saved = [(main, "load_model", main.load_model)]

        def missing():
            raise M.Axis2ModelUnavailable("gone")

        main.load_model = missing
        try:
            r = self.post()
        finally:
            SYN.unpatch(saved)
        self.assertEqual(r.status_code, 503)

    def test_health(self):
        h = self.client.get("/health").json()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["axis2_model"], M.MODEL_VERSION)


if __name__ == "__main__":
    unittest.main()
