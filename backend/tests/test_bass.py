"""Unit tests for backend/bass.py (pYIN bass extraction and per-beat aggregation) and the bass weighting in
chord_hmm.py. Run: python -m unittest discover -s backend/tests"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bass as BS  # noqa: E402
import chord_hmm as CH  # noqa: E402
import chord_vocabulary as CV  # noqa: E402

SR = 44100


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tone(midi, dur=1.0, harmonics=1, level=0.3, cents=0.0, sr=SR):
    t = np.arange(int(dur * sr)) / sr
    f = midi_hz(midi + cents / 100)
    y = sum(level / k * np.sin(2 * np.pi * k * f * t) for k in range(1, harmonics + 1))
    return y.astype(np.float32)


def dominant_pc(track, a=0.2, b=0.8):
    m = (track.time >= a) & (track.time < b) & (track.pitch_class >= 0)
    return int(np.bincount(track.pitch_class[m], minlength=12).argmax()) if m.any() else -1


class TestExtraction(unittest.TestCase):
    def test_low_notes_and_octaves(self):
        for midi in (28, 33, 36, 43, 55):               # E1 41 Hz, A1, C2, G2, G3
            tr = BS.extract_bass_track(tone(midi), SR, 0.0)
            self.assertEqual(dominant_pc(tr), midi % 12, midi)
            self.assertGreater(tr.voiced_share, 0.6)

    def test_strong_upper_harmonics(self):
        tr = BS.extract_bass_track(tone(31, harmonics=12), SR, 0.0)      # G1 sawtooth-like
        self.assertEqual(dominant_pc(tr), 7)

    def test_silence_empty_and_noise(self):
        for y in (np.zeros(SR, np.float32), np.zeros(0, np.float32)):
            tr = BS.extract_bass_track(y, SR, 0.0)
            self.assertEqual(tr.voiced_share, 0.0)
            b, q = BS.aggregate_longest(tr, np.arange(0, 1.01, 0.5))
            self.assertTrue(np.all(q == 0))
        noise = (0.05 * np.random.default_rng(0).standard_normal(SR)).astype(np.float32)
        b, q = BS.aggregate_longest(BS.extract_bass_track(noise, SR, 0.0), np.arange(0, 1.01, 0.25))
        self.assertLess(float(q.mean()), 0.3)

    def test_quiet_bass_still_tracked(self):
        tr = BS.extract_bass_track(tone(36, level=0.003), SR, 0.0)       # about -50 dBFS
        self.assertEqual(dominant_pc(tr), 0)

    def test_shared_tuning_offset(self):
        # a +40 c bass with the accompaniment's +40 c reference is still C; without it, it would be ambiguous
        tr = BS.extract_bass_track(tone(36, cents=40.0), SR, 0.40)
        self.assertEqual(dominant_pc(tr), 0)
        tr = BS.extract_bass_track(tone(36, cents=60.0), SR, 0.0)       # +60 c on an A440 grid reads as C#
        self.assertEqual(dominant_pc(tr), 1)

    def test_stereo_and_mono(self):
        y = tone(40)
        a = BS.extract_bass_track(y, SR, 0.0)
        b = BS.extract_bass_track(np.stack([y, y], axis=1), SR, 0.0)
        np.testing.assert_array_equal(a.pitch_class, b.pitch_class)

    def test_sample_rate(self):
        y = tone(38, sr=22050)
        self.assertEqual(dominant_pc(BS.extract_bass_track(y, 22050, 0.0)), 2)


class TestAggregation(unittest.TestCase):
    def track(self, pcs, conf=None, hop=0.01):
        pcs = np.asarray(pcs)
        t = np.arange(pcs.size) * hop
        conf = np.where(pcs >= 0, 0.9, 0.0) if conf is None else np.asarray(conf, float)
        return BS.BassTrack(t, np.where(pcs >= 0, 100.0, np.nan), conf, pcs, 0.0)

    def test_longest_run_and_reliability(self):
        # one 100-frame segment: 30 frames of C, 50 of G, 20 unvoiced -> G with q = 0.5
        tr = self.track([0] * 30 + [7] * 50 + [-1] * 20)
        b, q = BS.aggregate_longest(tr, np.array([0.0, 1.0]))
        self.assertEqual(int(b[0].argmax()), 7)
        self.assertAlmostEqual(q[0], 0.5)
        self.assertAlmostEqual(b[0].sum(), 1.0)

    def test_first_of_equal_runs_and_threshold(self):
        tr = self.track([2] * 40 + [9] * 40 + [-1] * 20)
        b, q = BS.aggregate_longest(tr, np.array([0.0, 1.0]))
        self.assertEqual(int(b[0].argmax()), 2)
        low = self.track([4] * 100, conf=[0.05] * 100)                # below the 0.1 voiced-probability threshold
        b, q = BS.aggregate_longest(low, np.array([0.0, 1.0]))
        self.assertEqual(q[0], 0.0)
        np.testing.assert_allclose(b[0], 1 / 12)

    def test_segment_boundaries(self):
        # frames belong to [edge_j, edge_j+1): a note change exactly on the edge is not shared
        tr = self.track([0] * 50 + [5] * 50)
        b, q = BS.aggregate_longest(tr, np.array([0.0, 0.5, 1.0]))
        self.assertEqual([int(x.argmax()) for x in b], [0, 5])
        np.testing.assert_allclose(q, [1.0, 1.0])
        b, q = BS.aggregate_longest(tr, np.array([0.0, 0.0, 1.0]))     # empty segment
        self.assertEqual(q[0], 0.0)


def ll(pc, q=1.0):
    b = np.zeros((1, 12))
    b[0, pc] = 1.0
    return CH.bass_loglik(b, np.array([q]))[0]


def idx(name):
    return CV.INTERP_NAMES.index(name)


class TestBassWeighting(unittest.TestCase):
    def test_table(self):
        T = CH.BASS_TABLE
        np.testing.assert_allclose(T.sum(1), 1.0)
        for qi, q in enumerate(CV.QUALITY_NAMES):
            self.assertAlmostEqual(T[qi, 0], 0.6)
            tones = CV.QUALITIES[q][1:]
            np.testing.assert_allclose(T[qi, list(tones)], (1 - 0.6 - 0.02 * (12 - len(tones) - 1)) / len(tones))
            others = [i for i in range(12) if i not in CV.QUALITIES[q]]
            np.testing.assert_allclose(T[qi, others], 0.02)

    def test_root_beats_chord_tone_beats_non_chord(self):
        x = ll(0)                                  # C in the bass
        self.assertGreater(x[idx("C")], x[idx("Am")])           # root vs third... C is the b3 of Am
        self.assertGreater(x[idx("Am")], x[idx("D")])           # chord tone vs non-chord tone
        self.assertGreater(x[idx("F")], x[idx("D")])            # C is the fifth of F
        self.assertTrue(np.isfinite(x).all())                    # a non-chord bass never eliminates a chord
        self.assertGreater(x[idx("D")], -np.inf)

    def test_inversion_still_supported(self):
        x = ll(4)                                  # E bass under C major (first inversion)
        self.assertGreater(x[idx("C")], 0.0)                     # better than no bass at all
        self.assertLess(x[idx("C")], x[idx("Em")])               # but the root reading is preferred: known cost

    def test_zero_reliability_is_exactly_neutral(self):
        for pc in range(12):
            self.assertTrue(np.all(ll(pc, q=0.0) == 0.0))
        b = np.full((3, 12), 1 / 12)
        self.assertTrue(np.all(CH.bass_loglik(b, np.ones(3)) == 0.0) or np.allclose(CH.bass_loglik(b, np.ones(3)), 0.0, atol=1e-15))

    def test_low_reliability_is_weak(self):
        strong, weak = ll(0, 1.0), ll(0, 0.1)
        self.assertLess(np.abs(weak).max(), 0.3 * np.abs(strong).max())       # log(12 (0.1*0.6 + 0.9/12)) = 0.48 vs 1.97
        self.assertEqual(int(np.argmax(weak)), int(np.argmax(strong)))

    def test_pedal_chord_tone_does_not_override(self):
        # a C pedal under a clear F major chroma (C is the fifth of F): F stays the top interpretation
        v = np.zeros((6, 12))
        v[:, [5, 9, 0]] = 1.0
        b = np.zeros((6, 12))
        b[:, 0] = 1.0
        r = CH.infer(v, b, np.ones(6))
        self.assertEqual(CV.INTERP_NAMES[int(np.nanargmax(r.weights[3]))], "F")

    def test_pedal_non_chord_tone_bias_is_a_known_limitation(self):
        # Characterization of a DOCUMENTED limitation (limitations.md): a reliable C pedal under a clear G major
        # chroma moves the top reading to the C-rooted Csus2 (C D G, which shares D and G). The bass term
        # (2 x [log(12*0.6) - log(12*0.02)] = 6.8 logits) slightly exceeds the cosine gap (0.33 / 0.05 = 6.7).
        # The compatibility of the chord tones G and D stays 1 under either reading.
        v = np.zeros((6, 12))
        v[:, [7, 11, 2]] = 1.0
        b = np.zeros((6, 12))
        b[:, 0] = 1.0
        r = CH.infer(v, b, np.ones(6))
        self.assertEqual(CV.INTERP_NAMES[int(np.nanargmax(r.weights[3]))], "Csus2")
        self.assertGreater(r.weights[3, CV.INTERP_NAMES.index("G")], 0.05)      # G keeps real weight
        self.assertAlmostEqual(r.H[3, 7], 1.0, places=3)
        self.assertAlmostEqual(r.H[3, 2], 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
