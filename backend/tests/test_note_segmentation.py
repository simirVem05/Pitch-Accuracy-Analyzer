"""Canonical note segmentation on synthetic f0 tracks, plus parity with the stored feature store."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import note_segmentation as NS  # noqa: E402

HOP = 0.02
REPO = Path(__file__).resolve().parents[2]
MAIN = REPO / "data" / "main_data"


def hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def track(parts, total_s=None):
    """parts: list of (start_s, end_s, midi or callable(t)->midi). Returns (times, f0 with NaN, conf)."""
    end = total_s or max(b for _a, b, _m in parts) + 0.2
    t = np.round(np.arange(0.0, end, HOP), 10)
    f = np.full(t.size, np.nan)
    for a, b, m in parts:
        mk = (t >= a - 1e-9) & (t < b - 1e-9)
        f[mk] = [hz(m(x) if callable(m) else m) for x in t[mk]]
    conf = np.where(np.isfinite(f), 0.9, 0.2)
    return t, f, conf


class TestBoundaries(unittest.TestCase):
    def test_hard_gap_splits_same_pitch(self):
        t, f, c = track([(0.0, 1.0, 60), (1.6, 2.6, 60)])          # 0.6 s rest > 0.5 s
        notes = NS.segment_notes(t, f, 0.0, confidence=c)
        self.assertEqual(len(notes), 2)
        self.assertEqual([n["target_note"] for n in notes], [60, 60])

    def test_short_gap_same_pitch_does_not_split(self):
        t, f, c = track([(0.0, 1.0, 60), (1.2, 2.2, 60)])          # 0.2 s dropout, same pitch
        notes = NS.segment_notes(t, f, 0.0, confidence=c)
        self.assertEqual(len(notes), 1)
        n = notes[0]
        # span includes the dropout; voiced duration does not
        self.assertAlmostEqual(n["duration_s"], 2.18, places=6)
        self.assertAlmostEqual(n["voiced_duration_s"], 100 * HOP, places=6)

    def test_short_gap_pitch_change_splits(self):
        t, f, c = track([(0.0, 1.0, 60), (1.2, 2.2, 62)])
        self.assertEqual([n["target_note"] for n in NS.segment_notes(t, f, 0.0, confidence=c)], [60, 62])

    def test_legato_semitone_step_commits(self):
        t, f, c = track([(0.0, 1.0, 60), (1.0, 2.0, 61)])
        self.assertEqual([n["target_note"] for n in NS.segment_notes(t, f, 0.0, confidence=c)], [60, 61])

    def test_vibrato_does_not_split(self):
        vib = lambda x: 64 + 0.3 * np.sin(2 * np.pi * 5.5 * x)     # +-30 c, 5.5 Hz  # noqa: E731
        t, f, c = track([(0.0, 2.0, vib)])
        notes = NS.segment_notes(t, f, 0.0, confidence=c)
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]["target_note"], 64)

    def test_short_fragment_dropped(self):
        t, f, c = track([(0.0, 1.0, 60), (2.0, 2.04, 67)])          # 2 voiced frames
        self.assertEqual(len(NS.segment_notes(t, f, 0.0, confidence=c)), 1)

    def test_no_voiced_frames(self):
        t = np.arange(0, 1, HOP)
        self.assertEqual(NS.segment_notes(t, np.full(t.size, np.nan), 0.0), [])


class TestTargetsAndFrames(unittest.TestCase):
    def test_target_from_core_not_onset(self):
        # A 30 c onset scoop stays inside the 40 c drift band, so it is part of the note; the
        # target and the core deviation come from the middle of the note, not its first frame.
        scoop = lambda x: 59.6 + 0.4 * min(x / 0.1, 1.0)            # first frame rounds to 60 at 59.6  # noqa: E731
        t, f, c = track([(0.0, 1.0, scoop)])
        notes = NS.segment_notes(t, f, 0.0, confidence=c)
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]["target_note"], 60)
        self.assertAlmostEqual(notes[0]["core_median_cents"], 0.0, places=6)
        self.assertLess(notes[0]["median_cents"], 1e-6)

    def test_scoop_across_a_semitone_is_not_absorbed(self):
        # A scoop that starts a full semitone low is committed as its own fragment (>= 3 frames)
        # by the semitone rule; the sustained note keeps its own target.
        scoop = lambda x: 59.0 + min(x / 0.1, 1.0)                   # noqa: E731
        t, f, c = track([(0.0, 1.0, scoop)])
        notes = NS.segment_notes(t, f, 0.0, confidence=c)
        self.assertEqual(notes[-1]["target_note"], 60)
        self.assertAlmostEqual(notes[-1]["core_median_cents"], 0.0, places=6)

    def test_tuning_corrected_target(self):
        t, f, c = track([(0.0, 1.0, 60.3)])                          # 30 c sharp of A440 grid
        n0 = NS.segment_notes(t, f, 0.0, confidence=c)[0]
        n1 = NS.segment_notes(t, f, 0.3, confidence=c)[0]            # accompaniment also +30 c
        self.assertAlmostEqual(n0["core_median_cents"], 30.0, places=6)
        self.assertAlmostEqual(n1["core_median_cents"], 0.0, places=6)

    def test_frame_alignment(self):
        t, f, c = track([(0.0, 0.5, 60), (0.6, 1.2, 64), (1.9, 2.5, 67)])
        c = c + np.linspace(0, 0.05, c.size)
        notes = NS.segment_notes(t, f, 0.0, confidence=c)
        for i, n in enumerate(notes):
            idx = n["frame_indices"]
            self.assertEqual(n["note_id"], i)
            self.assertTrue(np.all(np.isfinite(f[idx])))
            np.testing.assert_array_equal(n["frame_times"], t[idx])
            np.testing.assert_array_equal(n["f0_hz"], f[idx])
            np.testing.assert_array_equal(n["confidence"], c[idx])
            np.testing.assert_allclose(n["cents"], NS.cents_diff(f[idx], NS.midi_to_hz(n["target_note"])))
            self.assertEqual(n["n_voiced_frames"], idx.size)
            self.assertEqual(n["start"], t[idx[0]])
            self.assertEqual(n["end"], t[idx[-1]])
            self.assertEqual(n["pitch_class"], n["target_note"] % 12)
        ids = np.concatenate([n["frame_indices"] for n in notes])
        self.assertTrue(np.all(np.diff(ids) > 0))                    # disjoint, time ordered

    def test_confidence_shape_checked(self):
        t, f, c = track([(0.0, 1.0, 60)])
        with self.assertRaises(ValueError):
            NS.segment_notes(t, f, 0.0, confidence=c[:-1])


@unittest.skipUnless((MAIN / "manifest.json").exists(), "feature store (data/main_data) not present")
class TestStoreParity(unittest.TestCase):
    """The canonical segmentation must reproduce the stored v2 notes the Axis 2 model was trained on."""

    def test_two_songs_bitwise(self):
        songs = sorted(p.name for p in MAIN.iterdir() if (p / "notes.npz").exists())[:2]
        for song in songs:
            with np.load(MAIN / song / "harmony.npz", allow_pickle=False) as h:
                notes = NS.segment_notes(h["vocal_frame_times_s"], h["vocal_f0_hz"], float(h["tuning_offset_semitones"]),
                                         confidence=h["vocal_crepe_confidence"])
            with np.load(MAIN / song / "notes.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal([n["target_note"] for n in notes], z["target_midi_note"])
                np.testing.assert_array_equal([n["duration_s"] for n in notes], z["duration_s"])
                np.testing.assert_array_equal(np.concatenate([n["cents"] for n in notes]), z["contour_cents_deviation"])
                np.testing.assert_array_equal(np.concatenate([n["frame_indices"] for n in notes]), z["contour_source_frame_index"])


if __name__ == "__main__":
    unittest.main()
