"""Harmonic reference: chroma tuning units, accompaniment guard, A440 fallback, local reference."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import axis1_chord as AX  # noqa: E402
from bass import empty_track  # noqa: E402
import harmony  # noqa: E402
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

    def test_detuned_chroma_stays_on_its_chord(self):
        # With the semitone value passed straight to chroma_cens (the historical bug), these
        # triads leaked >0.4 of their mass into non-chord bins; with the conversion, < 0.1.
        for cents in (-40.0, 40.0, -20.0, 0.0):
            c = harmony.build_harmonic_context(triad(cents), np.zeros(0, np.float32), SR)
            self.assertEqual(c.chroma_version, "cens_v2_tuning_in_cqt_bins")
            self.assertAlmostEqual(c.tuning_cents, cents, delta=6.0)
            self.assertLess(non_chord_mass(c), 0.1, cents)

    def test_no_profile_argument(self):
        with self.assertRaises(TypeError):
            harmony.build_harmonic_context(triad(0.0), np.zeros(0, np.float32), SR, profile="v1_historical")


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
        self.assertEqual(c.tuning_source, harmony.TUNING_SOURCE_ACCOMPANIMENT)

    def test_quiet_genuine_accompaniment_present_quiet(self):
        c = self.ctx(self.chords * 10 ** (-30 / 20))
        self.assertEqual(c.accompaniment["status"], "PRESENT_QUIET")
        self.assertTrue(c.has_accompaniment)

    def test_silent_accompaniment_absent_and_a440(self):
        c = self.ctx(1e-6 * np.random.default_rng(0).standard_normal(self.vocal.size))
        self.assertEqual(c.accompaniment["status"], "ABSENT")
        self.assertFalse(c.has_accompaniment)
        self.assertEqual(c.tuning_source, harmony.TUNING_SOURCE_FALLBACK)
        self.assertEqual(c.tuning_semitones, 0.0)

    def test_faint_vocal_residue_absent(self):
        # a faint scaled copy of the voice (level ~0.006, the measured Demucs residue range)
        c = self.ctx(0.006 * self.vocal + 1e-6 * np.random.default_rng(1).standard_normal(self.vocal.size))
        self.assertEqual(c.accompaniment["status"], "ABSENT")
        self.assertFalse(c.has_accompaniment)
        self.assertEqual(c.tuning_semitones, 0.0)

    def test_quiet_unstructured_residue_only(self):
        c = self.ctx(0.04 * self.vocal)
        self.assertEqual(c.accompaniment["status"], "RESIDUE_ONLY", c.accompaniment)
        self.assertFalse(c.has_accompaniment)

    def test_no_vocal_stem_is_not_assessed(self):
        c = harmony.build_harmonic_context(self.chords, self.clicks, SYN.SR)
        self.assertEqual(c.accompaniment["status"], "NOT_ASSESSED")
        self.assertTrue(c.has_accompaniment)

    def test_local_reference_marks_unaccompanied_notes(self):
        other = self.chords.copy()
        other[: other.size // 2] = 0.0                 # accompaniment only in the second half
        c = self.ctx(other)
        self.assertTrue(c.has_accompaniment)
        notes = [{"start": a, "end": b} for a, b, _m in SYN.MELODY]
        mask, levels = harmony.local_reference_mask(notes, c)
        self.assertEqual(len(mask), len(notes))
        for n, ok, lv in zip(notes, mask, levels):
            if n["end"] < 6.0 - 0.6:
                self.assertFalse(ok, n)
            elif n["start"] > 6.0 + 0.6:
                self.assertTrue(ok, n)
                self.assertGreater(lv, 0.01)

    def test_untrusted_accompaniment_masks_every_note(self):
        c = self.ctx(1e-6 * np.random.default_rng(0).standard_normal(self.vocal.size))
        mask, levels = harmony.local_reference_mask([{"start": 1.0, "end": 2.0}], c)
        self.assertEqual(mask, [False])
        self.assertEqual(levels, [None])


class TestAxis1LocalMask(unittest.TestCase):
    def test_masked_notes_abstain(self):
        hop = 512 / 22050
        t = np.arange(400) * hop
        c = np.full((12, t.size), 0.05)
        c[[0, 4, 7], :] = 1.0
        segs = [{"start": 1.0, "end": 1.5, "target_note": 64, "pitch_class": 4, "duration_s": 0.5},
                {"start": 3.0, "end": 3.5, "target_note": 64, "pitch_class": 4, "duration_s": 0.5}]
        out = AX.score_harmonic_fit(segs, c, t, np.arange(0.5, t[-1], 0.5), empty_track(0.0), note_reference_mask=[False, True])
        json.dumps(out, allow_nan=False)
        n = {x["index"]: x for x in out["notes"]}
        self.assertFalse(n[0]["scored"])
        self.assertEqual(n[0]["reason_code"], "ABSTAIN_NO_LOCAL_HARMONIC_REFERENCE")
        self.assertEqual(n[0]["reference_status"], "NO_HARMONIC_REFERENCE")
        self.assertTrue(n[1]["scored"])
        self.assertAlmostEqual(n[1]["harmonic_compatibility"], 1.0, places=2)
        self.assertEqual(n[1]["dominant_chord"]["chord"], "C")
        self.assertEqual(out["summary"]["notes_without_local_reference"], 1)


if __name__ == "__main__":
    unittest.main()
