"""
End-to-end pipeline and API on synthetic stems: Demucs and CREPE are replaced (tests/synthetic.py),
the report is stubbed, and everything else -- audio checks, harmony, guard, segmentation, pYIN bass,
Axis 1, the frozen Axis 2 model, the response -- is production code. Needs the three model files.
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
import chord_hmm  # noqa: E402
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
                  "harmonic_reference_coverage", "mean_dominant_root_weight", "bass_evidence", "scored_note_coverage",
                  "status", "method"):
            self.assertIn(k, r["axis1"])
        self.assertEqual(r["axis1"]["method"], "chord_v2")
        for k in ("intonation_index", "intonation_index_status", "mean_absolute_predicted_deviation_cents",
                  "median_absolute_predicted_deviation_cents", "scored_note_coverage", "model_version", "status",
                  "raw_target_deviation"):
            self.assertIn(k, r["axis2"])
        for k in ("voiced_coverage", "tempo_bpm", "tuning_offset_cents", "tuning_source", "accompaniment", "beats", "notes_detected",
                  "bass", "processing_seconds", "input"):
            self.assertIn(k, r["audio_diagnostics"])
        for k in ("separation_s", "harmonic_context_s", "vocal_pitch_crepe_s", "note_segmentation_s", "bass_pitch_pyin_s",
                  "axis1_s", "axis2_s", "total_s"):
            self.assertIn(k, r["audio_diagnostics"]["processing_seconds"])
        self.assertEqual(r["report"], "REPORT")
        self.assertNotIn("diagnostics", r)
        blob = json.dumps(r)
        for legacy in ("key_compliance", "intonation_accuracy", "graph_points", "axis1_chord_v1", "evidence_status",
                       "evidence_distribution", "LOW_EVIDENCE", "chord_v1", "softmax"):
            self.assertNotIn(legacy, blob)

    def test_notes_share_ids_across_axes(self):
        notes = self.base["notes"]
        self.assertEqual(len(notes), len(SYN.MELODY))
        self.assertEqual([n["id"] for n in notes], list(range(len(notes))))
        self.assertEqual([n["target_midi"] for n in notes], [m for _a, _b, m in SYN.MELODY])
        for n in notes:
            self.assertIn("harmonic_fit", n["axis1"])
            self.assertIn("context_adjusted", n["axis1"])
            self.assertIn("reference_status", n["axis1"])
            self.assertIn("predicted_deviation_cents", n["axis2"])
            self.assertIn("crepe_confidence_mean", n)
            self.assertIn("sung_pitch_midi", n)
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
        self.assertTrue(d["chord_distributions"]["weights"])
        self.assertIn("top_interpretations", next(s for s in r["visualizations"]["chord_timeline"] if s["scored"]))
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
        for k in ("vocal_pitch_timeline", "intonation_timeline", "harmonic_fit_timeline",
                  "context_adjusted_harmonic_fit_timeline", "chord_timeline"):
            self.assertIn(k, v)
        self.assertGreater(len(v["intonation_timeline"]), len(self.base["notes"]))
        self.assertTrue(any(p[1] is None for p in v["intonation_timeline"]))   # pen lifts across rests
        ct = v["chord_timeline"]
        self.assertTrue(all({"start_s", "end_s", "scored", "top", "bass"} <= set(s) for s in ct))
        self.assertNotIn("top_interpretations", ct[0])                       # detail only on request
        self.assertEqual([s["top"]["chord"] for s in ct if s["scored"] and 0.5 < s["start_s"] < 2.5][:1], ["C"])


@unittest.skipUnless(MODELS_PRESENT, "frozen Axis 2 model files not provisioned")
class TestPipelineBassAndInputs(unittest.TestCase):
    def pinned(self, **kw):
        import harmony
        saved = [(harmony, "estimate_tuning_semitones", harmony.estimate_tuning_semitones)]
        harmony.estimate_tuning_semitones = lambda y, sr: 0.0
        try:
            return run(**kw)
        finally:
            SYN.unpatch(saved)

    def test_bass_reaches_axis1_only(self):
        no_bass = self.pinned(include_diagnostics=True)
        with_bass = self.pinned(bass=True, include_diagnostics=True)
        # Axis 2 is bit-identical whatever the bass does
        self.assertEqual([n["axis2"] for n in with_bass["notes"]], [n["axis2"] for n in no_bass["notes"]])
        self.assertEqual(with_bass["axis2"], no_bass["axis2"])
        b = with_bass["audio_diagnostics"]["bass"]
        self.assertTrue(b["extracted"])
        self.assertGreater(b["scored_segment_time_share_reliable"], 0.5)
        self.assertGreater(b["reliable_bass_relation_to_top_chord"]["root"], 0.8)
        self.assertEqual(no_bass["audio_diagnostics"]["bass"]["scored_segment_time_share_reliable"], 0.0)
        # the bass changes chord weights (it is evidence), and its contribution is visible in diagnostics
        self.assertNotEqual(with_bass["diagnostics"]["chord_distributions"]["weights"],
                            no_bass["diagnostics"]["chord_distributions"]["weights"])
        seg = next(x for x in with_bass["visualizations"]["chord_timeline"] if x["scored"] and x["bass"]["reliability"] > 0.5)
        self.assertIsNotNone(seg["bass"]["pitch_class"])
        self.assertIn("bass_loglik", seg["top_interpretations"][0])

    def test_vocal_never_changes_chord_weights(self):
        a = self.pinned(bass=True, include_diagnostics=True)
        b = self.pinned(bass=True, include_diagnostics=True, cents=35.0)
        self.assertEqual(a["diagnostics"]["chord_distributions"], b["diagnostics"]["chord_distributions"])
        self.assertEqual(a["visualizations"]["chord_timeline"], b["visualizations"]["chord_timeline"])
        self.assertNotEqual(a["axis2"]["mean_absolute_predicted_deviation_cents"], b["axis2"]["mean_absolute_predicted_deviation_cents"])
        self.assertEqual([(n["id"], n["start_s"], n["end_s"]) for n in a["notes"]], [(n["id"], n["start_s"], n["end_s"]) for n in b["notes"]])

    def test_bass_only_accompaniment_is_not_a_harmonic_reference(self):
        r = run(bass=True, other_silent=True)
        self.assertFalse(r["audio_diagnostics"]["accompaniment"]["trusted"])
        self.assertIsNone(r["axis1"]["harmonic_fit_index"])
        self.assertFalse(r["audio_diagnostics"]["bass"]["extracted"])
        self.assertEqual(r["axis2"]["status"], "SCORED")

    def test_missing_bass_is_neutral(self):
        r = self.pinned(bass=False)
        self.assertEqual(r["axis1"]["status"], "SCORED")
        self.assertGreater(r["axis1"]["harmonic_fit_index"], 0.9)

    def test_short_and_silent_audio(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            run(duration=1.5, melody=((0.2, 1.0, 64),))
        saved = [(main, "separate", main.separate)]
        z = SYN.make_stems(False)
        main.separate = lambda p: SYN.Stems(vocals=z.vocals * 0, other=z.other * 0, bass=z.bass * 0,
                                            percussive=z.percussive * 0, sample_rate=z.sample_rate)
        try:
            with self.assertRaisesRegex(ValueError, "silent"):
                main.run_analysis("x.wav", with_report=False)
        finally:
            SYN.unpatch(saved)


class TestAudioInput(unittest.TestCase):
    def test_probe(self):
        import tempfile
        import numpy as np
        import soundfile as sf
        from audio_input import probe_audio
        with tempfile.TemporaryDirectory() as d:
            ok = Path(d) / "ok.wav"
            sf.write(str(ok), np.zeros((44100 * 3, 2), dtype=np.float32), 44100)
            info = probe_audio(str(ok))
            self.assertTrue(info.probed)
            self.assertEqual((info.channels, info.sample_rate), (2, 44100))
            self.assertAlmostEqual(info.duration_s, 3.0)
            short = Path(d) / "short.wav"
            sf.write(str(short), np.zeros(4410, dtype=np.float32), 44100)
            with self.assertRaisesRegex(ValueError, "too short"):
                probe_audio(str(short))
            bad = Path(d) / "bad.wav"
            bad.write_bytes(b"RIFF0000WAVEnot really")
            self.assertFalse(probe_audio(str(bad)).probed)          # left to Demucs's decoder, which raises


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
        self.assertEqual(set(body), TOP_KEYS | {"diagnostics", "playback"})   # playback: API-only, null unless requested
        self.assertIsNone(body["diagnostics"])
        self.assertIsNone(body["playback"])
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

    def test_axis1_transitions_unavailable_is_503(self):
        saved = [(chord_hmm, "load_transitions", chord_hmm.load_transitions)]

        def missing(path=None):
            raise chord_hmm.Axis1ModelUnavailable("gone")

        chord_hmm.load_transitions = missing
        try:
            r = self.post()
        finally:
            SYN.unpatch(saved)
        self.assertEqual(r.status_code, 503)
        self.assertIn("harmonic-fit model", r.json()["detail"])

    def test_health(self):
        h = self.client.get("/health").json()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["axis2_model"], M.MODEL_VERSION)
        self.assertEqual(h["axis1_transitions"], chord_hmm.TRANSITIONS_VERSION)


if __name__ == "__main__":
    unittest.main()
