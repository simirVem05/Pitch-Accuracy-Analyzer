"""Unit tests for backend/axis1_chord.py (chord_v1). Run: python -m unittest discover -s backend/tests"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import axis1_chord as AX  # noqa: E402

HOP = 512 / 22050


def chroma(spans, duration, floor=0.05, seed=0):
    """(12, nf) CENS-like chroma: chord tones high, the rest a small noisy floor."""
    t = np.arange(int(duration / HOP)) * HOP
    rng = np.random.default_rng(seed)
    c = floor + 0.01 * rng.random((12, t.size))
    for a, b, pcs in spans:
        mk = (t >= a) & (t < b)
        for p in pcs:
            c[p % 12, mk] = 1.0
    return c, t


def note(start, end, midi):
    return {"start": float(start), "end": float(end), "target_note": int(midi), "pitch_class": int(midi) % 12,
            "duration_s": float(end - start), "core_median_cents": 0.0}


def beats(duration, ibi=0.5, start=0.0):
    return np.arange(start + ibi, duration, ibi)


def run(notes, spans, duration=8.0, beat_times=None, **kw):
    c, t = chroma(spans, duration)
    b = beats(duration) if beat_times is None else beat_times
    out = AX.score_chord_v1(notes, c, t, b, tempo_bpm=120.0, include_debug=True, **kw)
    json.dumps(out, allow_nan=False)
    return {n["index"]: n for n in out["notes"]}, out


C_MAJ = (0, 4, 7)
F_MAJ = (5, 9, 0)
G_MAJ = (7, 11, 2)


class TestTables(unittest.TestCase):
    def test_vocabulary(self):
        self.assertEqual(AX.K, 112)
        self.assertEqual(AX.VOCAB.names[0], "C")
        np.testing.assert_allclose(np.linalg.norm(AX.VOCAB.binary, axis=1), 1.0)

    def test_table_B_six_corrections(self):
        # the six experiment-6 corrections relative to experiment 2's table A
        self.assertEqual(AX.TABLE_B["maj"][6], 2)
        for q in ("sus2", "sus4", "power"):
            self.assertEqual(AX.TABLE_B[q][6], 2)
        self.assertEqual(AX.TABLE_B["dim"][5], 1)
        self.assertEqual(AX.TABLE_B["dim"][8], 1)
        # experiment 7's rejected changes are NOT applied
        self.assertEqual(AX.TABLE_B["min"][10], 1)       # b7 over minor stays T2
        self.assertEqual(AX.TABLE_B["min7"][2], 1)       # 9 over min7 stays T2
        self.assertEqual(AX.TABLE_B["maj7"][5], 2)       # 11 over maj7 stays T3
        self.assertEqual(AX.TABLE_B["sus2"][11], 2)      # maj7 over sus2 stays T3

    def test_merged_set_mean_and_spread(self):
        k = AX.VOCAB.names.index("Csus2/Gsus4")
        pts = AX.VOCAB.interp_points[k]
        self.assertEqual(pts.shape, (2, 12))
        np.testing.assert_allclose(AX.VOCAB.tiers[k], pts.mean(0))
        self.assertTrue(np.all(AX.VOCAB.band_lo[k] <= AX.VOCAB.tiers[k] + 1e-12))
        self.assertTrue(np.all(AX.VOCAB.band_hi[k] >= AX.VOCAB.tiers[k] - 1e-12))


class TestKnownChords(unittest.TestCase):
    def test_c_major_tiers(self):
        # over a clean C major: E chord tone, D stable 9th, F 11 tension, F# b5 (Table B: T3), C# clash
        notes = [note(1.0 + 1.2 * i, 1.6 + 1.2 * i, m) for i, m in enumerate((64, 62, 65, 66, 61))]
        out, summ = run(notes, [(0, 8, C_MAJ)])
        exp = [1.0, 2 / 3, 1 / 3, 1 / 3, 0.0]
        for i, e in enumerate(exp):
            self.assertTrue(out[i]["scored"])
            self.assertEqual(out[i]["evidence_status"], "CHORD")
            self.assertAlmostEqual(out[i]["harmonic_compatibility"], e, places=9)
            self.assertEqual(out[i]["debug"]["top_hypotheses"][0]["chord"], "C")
        self.assertEqual(out[0]["reason_code"], "T1_CHORD_TONE")
        self.assertEqual(out[1]["reason_code"], "T2_STABLE_EXTENSION")
        self.assertEqual(out[2]["reason_code"], "T3_TENSION")
        self.assertEqual(out[4]["reason_code"], "T4_CLASH")
        # rule band brackets the point and is wide for function-dependent cells (b7 over maj: [T3, T2])
        self.assertLessEqual(out[1]["rule_band"][0], out[1]["harmonic_compatibility"] + 1e-12)
        self.assertGreaterEqual(out[1]["rule_band"][1], out[1]["harmonic_compatibility"] - 1e-12)
        self.assertEqual(out[0]["chord_identity_spread"], 0.0)

    def test_minor_and_seventh(self):
        notes = [note(0.5, 1.2, 63), note(4.5, 5.2, 70)]          # Eb over Cm (T1); Bb over C7 (T1)
        out, _ = run(notes, [(0, 4, (0, 3, 7)), (4, 8, (0, 4, 7, 10))])
        self.assertAlmostEqual(out[0]["harmonic_compatibility"], 1.0)
        self.assertAlmostEqual(out[1]["harmonic_compatibility"], 1.0)
        self.assertEqual(out[1]["debug"]["top_hypotheses"][0]["chord"], "C7")

    def test_vocal_never_decides_chord(self):
        # the same accompaniment with different sung notes must give identical per-pc vectors
        a, _ = run([note(1.0, 2.0, 64)], [(0, 8, C_MAJ)])
        b, _ = run([note(1.0, 2.0, 61)], [(0, 8, C_MAJ)])
        self.assertEqual(a[0]["debug"]["H_all_pitch_classes"], b[0]["debug"]["H_all_pitch_classes"])
        self.assertEqual(a[0]["debug"]["top_hypotheses"], b[0]["debug"]["top_hypotheses"])


class TestEvidenceStates(unittest.TestCase):
    def test_flat_chroma_abstains(self):
        c = np.full((12, 400), 0.3)
        t = np.arange(400) * HOP
        out = AX.score_chord_v1([note(1.0, 2.0, 64)], c, t, beats(400 * HOP))
        json.dumps(out, allow_nan=False)
        n = out["notes"][0]
        self.assertFalse(n["scored"])
        self.assertEqual(n["evidence_status"], "INSUFFICIENT")
        self.assertIsNone(n["harmonic_compatibility"])
        self.assertIsNone(out["summary"]["harmonic_compatibility_index"])
        self.assertEqual(out["summary"]["notes_scored"], 0)

    def test_low_evidence_weights_are_softmax_not_probability(self):
        # a single dominant pitch class: informative chroma, but no template passes the excess-fit gate
        v = np.full((1, 12), 0.2)
        v[0, 0] = 1.0
        st = AX.segment_state(v)
        self.assertEqual(st.status[0], AX.STATUS_LOW)
        self.assertFalse(st.S[0].any())
        self.assertAlmostEqual(float(np.sum(st.weights[0])), 1.0)
        z = st.r[0] / AX.TAU
        e = np.exp(z - z.max())
        np.testing.assert_allclose(st.weights[0], e / e.sum())
        # the note-level debug output labels these weights as not-a-probability
        t = np.arange(200) * HOP
        c = np.tile(v.T, (1, 200))
        out = AX.score_chord_v1([note(0.5, 1.0, 60)], c, t, beats(200 * HOP), include_debug=True)
        self.assertEqual(out["notes"][0]["evidence_status"], AX.STATUS_LOW)
        self.assertIn("NOT a probability", out["notes"][0]["debug"]["weight_kind"])
        # every segment status is one of the three and INSUFFICIENT rows are NaN
        v2 = np.vstack([v, np.full((1, 12), 0.5)])
        st2 = AX.segment_state(v2)
        self.assertEqual(st2.status[1], AX.STATUS_INSUFF)
        self.assertTrue(np.all(np.isnan(st2.weights[1])))

    def test_chord_weights_are_excess_fit_shares(self):
        v = np.full((1, 12), 0.05)
        v[0, list(C_MAJ)] = 1.0
        st = AX.segment_state(v)
        self.assertEqual(st.status[0], AX.STATUS_CHORD)
        x = np.where(st.S[0], st.c[0], 0.0)
        np.testing.assert_allclose(st.weights[0], x / x.sum())
        self.assertTrue(np.all(st.c[0][st.S[0]] >= AX.GAMMA))

    def test_no_accompaniment_unscored(self):
        c, t = chroma([(0, 8, C_MAJ)], 8.0)
        out = AX.score_chord_v1([note(1.0, 2.0, 64)], c, t, beats(8.0), has_accompaniment=False)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["summary"]["status"], AX.STATUS_NO_REFERENCE)
        self.assertFalse(out["notes"][0]["scored"])

    def test_nonfinite_or_empty_chroma_unscored(self):
        c, t = chroma([(0, 8, C_MAJ)], 8.0)
        c[3, 10] = np.nan
        out = AX.score_chord_v1([note(1.0, 2.0, 64)], c, t, beats(8.0))
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["summary"]["status"], AX.STATUS_NO_REFERENCE)
        out = AX.score_chord_v1([note(1.0, 2.0, 64)], np.zeros((12, 0)), np.zeros(0), np.zeros(0))
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["summary"]["status"], AX.STATUS_NO_REFERENCE)

    def test_no_notes(self):
        c, t = chroma([(0, 8, C_MAJ)], 8.0)
        out = AX.score_chord_v1([], c, t, beats(8.0))
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["summary"]["notes_total"], 0)


class TestTiming(unittest.TestCase):
    def test_note_crossing_chord_change_is_overlap_weighted(self):
        # E over C (T1) for 0.5 s then over F (maj7 of F: T2) for 0.5 s -> (1 + 2/3) / 2
        out, _ = run([note(1.5, 2.5, 64)], [(0, 2, C_MAJ), (2, 8, F_MAJ)])
        self.assertAlmostEqual(out[0]["harmonic_compatibility"], (1 + 2 / 3) / 2, places=9)

    def test_boundary_note_only_in_one_segment(self):
        out, _ = run([note(2.0, 2.5, 69)], [(0, 2, C_MAJ), (2, 8, F_MAJ)])
        self.assertAlmostEqual(out[0]["harmonic_compatibility"], 1.0, places=9)   # A in F

    def test_no_beats_uses_fixed_grid_and_flags_it(self):
        out, s = run([note(1.0, 1.5, 64)], [(0, 8, C_MAJ)], beat_times=np.zeros(0))
        self.assertEqual(s["diagnostics"]["beats"]["grid"], "fixed_0.5s_no_beats")
        self.assertEqual(s["diagnostics"]["beats"]["extrapolated_time_share"], 1.0)
        self.assertAlmostEqual(out[0]["harmonic_compatibility"], 1.0)

    def test_partial_beats_report_extrapolation(self):
        b = np.arange(4.0, 8.0, 0.5)                      # beats only in the second half
        out, s = run([note(1.0, 1.5, 64), note(5.0, 5.5, 64)], [(0, 8, C_MAJ)], beat_times=b)
        bd = s["diagnostics"]["beats"]
        self.assertAlmostEqual(bd["tracked_span_share"], 3.5 / (s["diagnostics"]["beats"]["analysis_duration_s"]), places=2)
        self.assertGreater(bd["extrapolated_time_share"], 0.4)
        self.assertEqual(out[0]["beat_extrapolated_share"], 1.0)
        self.assertEqual(out[1]["beat_extrapolated_share"], 0.0)

    def test_short_and_zero_length_notes(self):
        out, _ = run([note(1.0, 1.0, 64), note(2.0, 2.02, 64), note(3.0, 6.0, 64)], [(0, 8, C_MAJ)])
        for i in range(3):
            self.assertTrue(out[i]["scored"])
            self.assertAlmostEqual(out[i]["harmonic_compatibility"], 1.0)

    def test_note_beyond_chroma_uses_nearest_segment(self):
        out, _ = run([note(9.0, 9.5, 64)], [(0, 8, C_MAJ)], duration=8.0)
        self.assertTrue(out[0]["scored"])

    def test_unsorted_input_and_no_mutation(self):
        notes = [note(3.0, 3.5, 64), note(1.0, 1.5, 67)]
        before = copy.deepcopy(notes)
        out, _ = run(notes, [(0, 8, C_MAJ)])
        self.assertEqual(notes, before)
        self.assertEqual(out[0]["start_s"], 3.0)          # index refers to the caller's order
        self.assertEqual(out[1]["start_s"], 1.0)

    def test_pitch_class_must_match_target(self):
        bad = note(1.0, 1.5, 64)
        bad["pitch_class"] = 3
        c, t = chroma([(0, 8, C_MAJ)], 8.0)
        with self.assertRaises(ValueError):
            AX.score_chord_v1([bad], c, t, beats(8.0))


def seq(pitches, start=1.0, d=0.3, gap=0.05):
    out, t = [], start
    for m, dd in pitches:
        dd = d if dd is None else dd
        out.append(note(t, t + dd, m))
        t += dd + gap
    return out


class TestContext(unittest.TestCase):
    def rule(self, notes, spans, i, **kw):
        out, _ = run(notes, spans, **kw)
        return out[i]["context"]["rule"], out[i]

    def test_passing(self):
        r, n = self.rule(seq([(64, None), (65, None), (67, None)]), [(0, 8, C_MAJ)], 1)   # E F G over C
        self.assertEqual(r, "PASSING")
        self.assertAlmostEqual(n["harmonic_compatibility"], 1 / 3)
        self.assertAlmostEqual(n["context"]["adjusted"], 2 / 3)

    def test_neighbor_requires_return(self):
        r, _ = self.rule(seq([(64, None), (65, None), (64, None)]), [(0, 8, C_MAJ)], 1)   # E F E
        self.assertEqual(r, "NEIGHBOR")
        r, _ = self.rule(seq([(64, None), (65, None), (62, None)]), [(0, 8, C_MAJ)], 1)   # E F D: no return, leap
        self.assertIsNone(r)

    def test_duration_limit_0_35_s(self):
        r, _ = self.rule(seq([(64, None), (65, 0.35), (67, None)]), [(0, 8, C_MAJ)], 1)
        self.assertEqual(r, "PASSING")
        r, _ = self.rule(seq([(64, None), (65, 0.36), (67, None)]), [(0, 8, C_MAJ)], 1)
        self.assertIsNone(r)

    def test_gap_breaks_neighbours(self):
        r, _ = self.rule(seq([(64, None), (65, None), (67, None)], gap=0.31), [(0, 8, C_MAJ)], 1)
        self.assertIsNone(r)

    def test_unsupported_neighbour_blocks_lift(self):
        # F# F D# over C: F is a candidate (T3) moving stepwise in one direction, but both
        # neighbours are T3 (unsupported), so it is not forgiven as a passing tone
        r, n = self.rule(seq([(66, None), (65, None), (63, None)]), [(0, 8, C_MAJ)], 1)
        self.assertAlmostEqual(n["harmonic_compatibility"], 1 / 3)
        self.assertIsNone(r)
        r, _ = self.rule(seq([(67, None), (65, None), (64, None)]), [(0, 8, C_MAJ)], 1)   # G F E: supported
        self.assertEqual(r, "PASSING")

    def test_old_rules_not_forgiven(self):
        cm = [(0, 8, C_MAJ)]
        # STEP_RESOLUTION: sustained unprepared F resolving to E -- not lifted
        self.assertIsNone(self.rule(seq([(60, 0.4), (65, 0.8), (64, None)], gap=0.05), cm, 1)[0])
        # ESCAPE: step in (E->F), leap out (F->C)
        self.assertIsNone(self.rule(seq([(64, None), (65, None), (60, None)]), cm, 1)[0])
        # APPOGGIATURA: leap in (C->F), step out (F->E)
        self.assertIsNone(self.rule(seq([(60, None), (65, None), (64, None)]), cm, 1)[0])

    def test_suspension_prepared_and_optional(self):
        # F over F major (supported), held into C major as F (T3), resolves down to E
        notes = [note(1.4, 1.95, 65), note(2.0, 2.6, 65), note(2.65, 3.2, 64)]
        spans = [(0, 2, F_MAJ), (2, 8, C_MAJ)]
        r, n = self.rule(notes, spans, 1)
        self.assertEqual(r, "SUSPENSION")
        r, _ = self.rule(notes, spans, 1, context=AX.ContextConfig(suspension=False))
        self.assertIsNone(r)

    def test_anticipation_same_pitch(self):
        # F over C (T3) just before F major, then F repeated over F major
        notes = [note(1.4, 1.9, 65), note(2.0, 2.6, 65)]
        spans = [(0, 1.95, C_MAJ), (1.95, 8, F_MAJ)]
        r, _ = self.rule(notes, spans, 0)
        self.assertEqual(r, "ANTICIPATION")
        r, _ = self.rule(notes, spans, 0, context=AX.ContextConfig(anticipation=False))
        self.assertIsNone(r)

    def test_context_disabled_is_separate(self):
        out, s = run(seq([(64, None), (65, None), (67, None)]), [(0, 8, C_MAJ)], context=AX.ContextConfig(enabled=False))
        self.assertIsNone(out[1]["context"])
        self.assertIsNone(s["summary"]["context_adjusted_index"])
        self.assertFalse(s["summary"]["context_enabled"])
        self.assertAlmostEqual(out[1]["harmonic_compatibility"], 1 / 3)   # instantaneous score unaffected

    def test_context_never_changes_instantaneous(self):
        on, s_on = run(seq([(64, None), (65, None), (67, None)]), [(0, 8, C_MAJ)])
        off, s_off = run(seq([(64, None), (65, None), (67, None)]), [(0, 8, C_MAJ)], context=AX.ContextConfig(enabled=False))
        self.assertEqual(s_on["summary"]["harmonic_compatibility_index"], s_off["summary"]["harmonic_compatibility_index"])
        self.assertGreater(s_on["summary"]["context_adjusted_index"], s_on["summary"]["harmonic_compatibility_index"])


class TestDiagnostics(unittest.TestCase):
    def test_tuning_flags(self):
        d = AX.tuning_diagnostics(42.0, np.array([45.0, 10.0]), np.array([1.0, 3.0]))
        self.assertTrue(d["near_quarter_tone"])
        self.assertAlmostEqual(d["note_time_share_near_half_semitone"], 0.25)
        d = AX.tuning_diagnostics(5.0, np.array([np.nan]), np.array([1.0]))
        self.assertFalse(d["near_quarter_tone"])
        self.assertIsNone(d["note_core_cents_median"])

    def test_tempo_flag(self):
        t = np.arange(800) * HOP
        b = np.arange(0.5, t[-1], 1.2)                    # 50 BPM
        e = AX.beat_segments(t, b)
        d = AX.beat_diagnostics(t, b, 50.0, e, np.array([1.0]), np.array([2.0]))
        self.assertTrue(d["tempo_outside_typical_range"])
        self.assertEqual(d["internal_gaps"], 0)


if __name__ == "__main__":
    unittest.main()
