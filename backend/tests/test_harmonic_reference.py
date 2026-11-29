"""Tests for the v2 harmonic profile: chroma tuning units, accompaniment guard, tuning fallback."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import harmony  # noqa: E402
import main  # noqa: E402
import synthetic as SYN  # noqa: E402

SR = 22050


def triad(cents: float, dur: float = 4.0, level: float = 0.1) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for m in (60, 64, 67, 72):
        f = 440 * 2 ** ((m - 69 + cents / 100) / 12)
        for k in range(1, 7):
            y += 0.6 ** (k - 1) * np.sin(2 * np.pi * k * f * t)
    return (level * y / np.max(np.abs(y))).astype(np.float32)


def non_chord_mass(ctx) -> float:
    m = ctx.salience.mean(axis=1)
    m = m / m.max()
    return float(np.sum(np.delete(m, [0, 4, 7])))


class TestTuningUnits(unittest.TestCase):
    def test_conversion(self):
        self.assertAlmostEqual(harmony.tuning_semitones_to_cqt_bins(0.4, 36), 1.2)
        self.assertAlmostEqual(harmony.tuning_semitones_to_cqt_bins(0.4, 12), 0.4)
        self.assertAlmostEqual(harmony.tuning_semitones_to_cqt_bins(-0.25, 24), -0.5)

    def test_detuned_chroma_v2_vs_historical(self):
        for cents in (-40.0, 40.0, -48.0, 48.0):
            y = triad(cents)
            v2 = harmony.build_harmonic_context(y, np.zeros(0, np.float32), SR)
            v1 = harmony.build_harmonic_context(y, np.zeros(0, np.float32), SR, profile="v1_historical")
            self.assertEqual(v2.chroma_version, "cens_v2_tuning_in_cqt_bins")
            self.assertEqual(v1.chroma_version, "cens_v1_tuning_in_semitones_bug")
            self.assertAlmostEqual(v2.tuning_semitones, v1.tuning_semitones)      # same estimate, different use
            if abs(cents) <= 40:
                self.assertLess(non_chord_mass(v2), 0.1, cents)
                self.assertGreater(non_chord_mass(v1), 0.4, cents)

    def test_in_tune_unchanged_in_practice(self):
        y = triad(0.0)
        v2 = harmony.build_harmonic_context(y, np.zeros(0, np.float32), SR)
        v1 = harmony.build_harmonic_context(y, np.zeros(0, np.float32), SR, profile="v1_historical")
        self.assertLess(np.max(np.abs(v2.salience - v1.salience)), 0.02)

    def test_unknown_profile(self):
        with self.assertRaises(ValueError):
            harmony.build_harmonic_context(triad(0.0), np.zeros(0, np.float32), SR, profile="v3")


class TestAccompanimentGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocal = SYN.vocal_audio(12.0)
        cls.chords = SYN.chord_audio(12.0)
        cls.clicks = SYN.click_track(12.0)

    def ctx(self, other):
        return harmony.build_harmonic_context(other.astype(np.float32), self.clicks, SYN.SR, vocals=self.vocal)

    def test_normal_mix_present(self):
        c = self.ctx(self.chords)
        self.assertEqual(c.accompaniment["status"], "PRESENT")
        self.assertTrue(c.has_accompaniment)
        self.assertEqual(c.tuning_source, "accompaniment")

    def test_quiet_genuine_accompaniment_present_quiet(self):
        c = self.ctx(self.chords * 10 ** (-30 / 20))
        self.assertEqual(c.accompaniment["status"], "PRESENT_QUIET")
        self.assertTrue(c.has_accompaniment)

    def test_silent_accompaniment_absent_and_a440(self):
        c = self.ctx(1e-6 * np.random.default_rng(0).standard_normal(self.vocal.size))
        self.assertEqual(c.accompaniment["status"], "ABSENT")
        self.assertFalse(c.has_accompaniment)
        self.assertEqual(c.tuning_source, "fallback_a440_no_trusted_accompaniment")
        self.assertEqual(c.tuning_semitones, 0.0)

    def test_faint_vocal_residue_absent(self):
        # a faint scaled copy of the voice (level ~0.006, the measured Demucs residue range) -> not trusted
        c = self.ctx(0.006 * self.vocal + 1e-6 * np.random.default_rng(1).standard_normal(self.vocal.size))
        self.assertEqual(c.accompaniment["status"], "ABSENT")
        self.assertFalse(c.has_accompaniment)
        self.assertEqual(c.tuning_semitones, 0.0)

    def test_quiet_unstructured_residue_only(self):
        # quiet-zone level but no chord structure (a louder copy of the melody) -> RESIDUE_ONLY
        c = self.ctx(0.04 * self.vocal)
        self.assertEqual(c.accompaniment["status"], "RESIDUE_ONLY", c.accompaniment)
        self.assertFalse(c.has_accompaniment)

    def test_local_reference_marks_unaccompanied_notes(self):
        other = self.chords.copy()
        other[: other.size // 2] = 0.0                 # accompaniment only in the second half
        c = self.ctx(other)
        self.assertTrue(c.has_accompaniment)
        segs = [{"start": a, "end": b, "pitch_class": m % 12, "target_note": m, "duration_s": b - a}
                for a, b, m in SYN.MELODY]
        segs = harmony.score_key_compliance(segs, c)
        mask = harmony.apply_local_reference(segs, c)
        half = 6.0                                       # synthetic accompaniment starts here
        for seg, ok in zip(segs, mask):
            if seg["end"] < half - 0.6:
                self.assertFalse(ok, seg)
                self.assertIsNone(seg["key_compliance"])
            elif seg["start"] > half + 0.6:
                self.assertTrue(ok, seg)
                self.assertIsNotNone(seg["key_compliance"])

    def test_no_vocal_stem_is_not_assessed(self):
        c = harmony.build_harmonic_context(self.chords, self.clicks, SYN.SR)
        self.assertEqual(c.accompaniment["status"], "NOT_ASSESSED")
        self.assertTrue(c.has_accompaniment)

    def test_historical_guard_kept(self):
        c = harmony.build_harmonic_context(self.chords * 10 ** (-30 / 20), self.clicks, SYN.SR, vocals=self.vocal, profile="v1_historical")
        self.assertIsNone(c.accompaniment)
        self.assertEqual(c.profile, "v1_historical")


class TestBackendFallback(unittest.TestCase):
    def test_a_cappella_unscored_axis2_on_a440(self):
        saved = SYN.patch_backend(main, accompaniment=False)
        try:
            _, m, _ = main.run_backend("x.wav", with_report=False, axis1_method="chord_v1")
            _, mh, _ = main.run_backend("x.wav", with_report=False, harmonic_profile="v1_historical")
        finally:
            SYN.unpatch(saved)
        ref = m["harmonic_reference"]
        self.assertFalse(ref["accompaniment_trusted"])
        self.assertIn(ref["accompaniment_status"], ("ABSENT", "RESIDUE_ONLY"))
        self.assertEqual(ref["tuning_source"], "fallback_a440_no_trusted_accompaniment")
        self.assertEqual(m["tuning_offset_cents"], 0.0)
        self.assertIsNone(m["key_compliance"])
        self.assertEqual(m["axis1_chord_v1"]["summary"]["status"], "NO_HARMONIC_REFERENCE")
        self.assertEqual(m["axis1_chord_v1"]["summary"]["unscored_reason"], ref["accompaniment_reason"])
        json.dumps(main._to_jsonable(m), allow_nan=False)
        self.assertNotIn("harmonic_reference", mh)
        p = main.build_report_prompt(m)
        self.assertIn("standard A440 pitch", p)


class TestChordV1LocalMask(unittest.TestCase):
    def test_masked_notes_unscored(self):
        import axis1_chord as AX
        hop = 512 / 22050
        t = np.arange(400) * hop
        c = np.full((12, t.size), 0.05)
        c[[0, 4, 7], :] = 1.0
        segs = [{"start": 1.0, "end": 1.5, "target_note": 64, "pitch_class": 4, "duration_s": 0.5},
                {"start": 3.0, "end": 3.5, "target_note": 64, "pitch_class": 4, "duration_s": 0.5}]
        out = AX.score_chord_v1(segs, c, t, np.arange(0.5, t[-1], 0.5), note_reference_mask=[False, True])
        json.dumps(out, allow_nan=False)
        n = {x["index"]: x for x in out["notes"]}
        self.assertFalse(n[0]["scored"])
        self.assertEqual(n[0]["reason_code"], "ABSTAIN_NO_LOCAL_HARMONIC_REFERENCE")
        self.assertEqual(n[0]["evidence_status"], "NO_HARMONIC_REFERENCE")
        self.assertTrue(n[1]["scored"])
        self.assertAlmostEqual(n[1]["harmonic_compatibility"], 1.0)
        self.assertEqual(out["summary"]["notes_without_local_reference"], 1)
        # without a mask the scorer is unchanged
        out2 = AX.score_chord_v1(segs, c, t, np.arange(0.5, t[-1], 0.5))
        self.assertTrue(all(x["scored"] for x in out2["notes"]))


if __name__ == "__main__":
    unittest.main()
