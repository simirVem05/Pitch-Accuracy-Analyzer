"""
Integration tests: run_backend, the API and the report prompt with chord_v1 opt-in.

Demucs and CREPE are replaced by synthetic stems / pitch tracks (tests/synthetic.py);
the report is stubbed so no network call is made. Everything else is production code.
Run: python -m unittest discover -s backend/tests
"""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import main  # noqa: E402
import synthetic as SYN  # noqa: E402

LEGACY_KEYS = {"key_compliance", "intonation_accuracy", "median_cents_deviation", "total_notes_analyzed",
               "notes_scored_for_key", "voiced_coverage", "tuning_offset_cents", "tempo_bpm", "has_accompaniment"}
V2_KEYS = LEGACY_KEYS | {"harmonic_reference"}      # default (v2) profile adds one diagnostics block


class _Patched(unittest.TestCase):
    accompaniment = True

    @classmethod
    def setUpClass(cls):
        cls._saved = SYN.patch_backend(main, accompaniment=cls.accompaniment)
        cls.legacy = main.run_backend("synthetic.wav", with_report=False)
        cls.chord = main.run_backend("synthetic.wav", with_report=False, axis1_method="chord_v1")

    @classmethod
    def tearDownClass(cls):
        SYN.unpatch(cls._saved)


class TestRunBackend(_Patched):
    def test_legacy_metrics_contract(self):
        _, m, _ = self.legacy
        self.assertEqual(set(m), V2_KEYS)
        self.assertIsNotNone(m["key_compliance"])
        self.assertEqual(m["harmonic_reference"]["profile"], "v2")
        self.assertEqual(m["harmonic_reference"]["accompaniment_status"], "PRESENT")
        _, mh, _ = main.run_backend("synthetic.wav", with_report=False, harmonic_profile="v1_historical")
        self.assertEqual(set(mh), LEGACY_KEYS)                         # historical profile: original contract

    def test_chord_v1_adds_only_new_fields(self):
        _, m_leg, _ = self.legacy
        _, m, _ = self.chord
        self.assertEqual(set(m) - V2_KEYS, {"axis1_method", "axis1_chord_v1"})
        self.assertEqual({k: m[k] for k in V2_KEYS}, m_leg)              # legacy values identical
        self.assertEqual(m["axis1_method"], "chord_v1")

    def test_axis2_and_graph_unchanged(self):
        g_leg, m_leg, _ = self.legacy
        g, m, _ = self.chord
        self.assertEqual(g, g_leg)
        for k in ("intonation_accuracy", "median_cents_deviation"):
            self.assertEqual(m[k], m_leg[k])

    def test_chord_v1_valid_and_json_safe(self):
        _, m, _ = self.chord
        c = m["axis1_chord_v1"]
        json.dumps(main._to_jsonable(m), allow_nan=False)
        s = c["summary"]
        self.assertEqual(s["status"], "SCORED")
        self.assertEqual(s["notes_total"], m["total_notes_analyzed"])
        # a melody of chord tones over clean synthetic chords scores near the top of the scale
        self.assertGreater(s["harmonic_compatibility_index"], 0.9)
        self.assertGreaterEqual(s["scored_note_time_share"], 0.99)
        self.assertIn("not a percentage", s["interpretation"])
        for n in c["notes"]:
            self.assertNotIn("debug", n)                                 # debug only on request
        self.assertEqual(c["config"]["tier_table"], "B (experiment 6)")
        bd = c["diagnostics"]["beats"]
        self.assertGreater(bd["n_tracked_beats"], 10)
        # 120 BPM clicks: the tracker reports a frame-quantized tempo; the mean IBI recovers it
        self.assertAlmostEqual(bd["tempo_bpm_from_mean_ibi"], 120.0, delta=1.0)
        self.assertFalse(bd["tempo_outside_typical_range"])

    def test_debug_flag(self):
        _, m, _ = main.run_backend("synthetic.wav", with_report=False, axis1_method="chord_v1", axis1_debug=True)
        self.assertIn("debug", m["axis1_chord_v1"]["notes"][0])
        json.dumps(main._to_jsonable(m), allow_nan=False)

    def test_unknown_method_rejected_before_separation(self):
        calls = []
        orig = main.separate
        main.separate = lambda p: calls.append(p)
        try:
            with self.assertRaises(ValueError):
                main.run_backend("x.wav", with_report=False, axis1_method="chord_v2")
        finally:
            main.separate = orig
        self.assertEqual(calls, [])

    def test_report_prompt(self):
        _, m_leg, _ = self.legacy
        _, m, _ = self.chord
        self.assertEqual(main.build_report_prompt(m_leg), main.build_gemini_prompt(m_leg))
        p = main.build_report_prompt(m)
        self.assertIn("EXPERIMENTAL CHORD-BASED INDEX", p)
        self.assertIn("NOT a percentage", p)
        self.assertNotIn("nan", p.lower().replace("never combine", ""))
        self.assertNotIn("synthetic.wav", p)
        # legacy part of the prompt is preserved verbatim around the insertion
        self.assertTrue(p.startswith(main.build_gemini_prompt(m).split("\n\nContext:\n")[0]))


class TestNoAccompaniment(_Patched):
    accompaniment = False

    def test_unscored_both_methods(self):
        _, m_leg, _ = self.legacy
        _, m, _ = self.chord
        self.assertIsNone(m_leg["key_compliance"])
        self.assertIsNone(m["key_compliance"])
        c = m["axis1_chord_v1"]
        self.assertEqual(c["summary"]["status"], "NO_HARMONIC_REFERENCE")
        self.assertIsNone(c["summary"]["harmonic_compatibility_index"])
        self.assertTrue(all(not n["scored"] for n in c["notes"]))
        json.dumps(main._to_jsonable(m), allow_nan=False)
        self.assertIn("NOT MEASURED", main.build_report_prompt(m))


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        import api
        cls._saved = SYN.patch_backend(main, accompaniment=True, report="REPORT")
        cls.client = TestClient(api.app)

    @classmethod
    def tearDownClass(cls):
        SYN.unpatch(cls._saved)

    def post(self, **data):
        files = {"file": ("song.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")}
        return self.client.post("/analyze", files=files, data=data)

    def test_default_is_legacy(self):
        r = self.post()
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(set(body), {"metrics", "graph_points", "report"})
        self.assertEqual(set(body["metrics"]), V2_KEYS)
        self.assertEqual(body["report"], "REPORT")
        r2 = self.post(axis1_method="legacy")
        self.assertEqual(r2.json(), body)

    def test_chord_v1_backward_compatible(self):
        leg = self.post().json()
        r = self.post(axis1_method="chord_v1")
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual({k: body["metrics"][k] for k in V2_KEYS}, leg["metrics"])
        self.assertEqual(body["graph_points"], leg["graph_points"])
        self.assertIn("axis1_chord_v1", body["metrics"])
        json.loads(r.text)                                                # strict JSON

    def test_invalid_method_and_existing_validation(self):
        self.assertEqual(self.post(axis1_method="bogus").status_code, 400)
        files = {"file": ("song.txt", io.BytesIO(b"x"), "text/plain")}
        self.assertEqual(self.client.post("/analyze", files=files).status_code, 415)
        files = {"file": ("song.wav", io.BytesIO(b""), "audio/wav")}
        self.assertEqual(self.client.post("/analyze", files=files).status_code, 400)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
