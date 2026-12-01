"""Unit tests for backend/axis1_chord.py (chord_v2) and chord_vocabulary.py. Run: python -m unittest discover -s backend/tests"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import axis1_chord as AX  # noqa: E402
import chord_vocabulary as CV  # noqa: E402
from bass import BassTrack, empty_track  # noqa: E402
from chord_evidence import beat_segments  # noqa: E402

HOP = 512 / 22050
NO_BASS = empty_track(0.0)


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


def bass_track(spans, duration, hop=0.01, prob=0.9):
    """Synthetic pYIN-like track: (start, end, pitch class) spans voiced at `prob`, unvoiced elsewhere."""
    t = np.arange(0.0, duration, hop)
    pc = np.full(t.size, -1)
    for a, b, p in spans:
        pc[(t >= a) & (t < b)] = p
    conf = np.where(pc >= 0, prob, 0.0)
    f0 = np.where(pc >= 0, 440.0 * 2 ** ((36 + pc - 69) / 12), np.nan)
    return BassTrack(t, f0, conf, pc, 0.0)


def run(notes, spans, duration=8.0, beat_times=None, bass=None, **kw):
    c, t = chroma(spans, duration)
    b = beats(duration) if beat_times is None else beat_times
    out = AX.score_harmonic_fit(notes, c, t, b, NO_BASS if bass is None else bass, tempo_bpm=120.0, include_debug=True, **kw)
    json.dumps({k: v for k, v in out.items() if k != "arrays"}, allow_nan=False)
    return {n["index"]: n for n in out["notes"]}, out


C_MAJ = (0, 4, 7)
F_MAJ = (5, 9, 0)
G_MAJ = (7, 11, 2)


class TestVocabulary(unittest.TestCase):
    def test_counts_and_order(self):
        self.assertEqual(CV.NI, 132)
        self.assertEqual(CV.K, 112)
        self.assertEqual(CV.INTERPRETATIONS[0], ("maj", 0))
        self.assertEqual(CV.INTERPRETATIONS[12 * 7 + 7], ("dom7", 7))
        self.assertEqual(CV.INTERP_NAMES[12 * 7 + 7], "G7")
        np.testing.assert_allclose(np.linalg.norm(CV.SETS.binary, axis=1), 1.0)

    def test_rows_are_rotated_table_b(self):
        for i, (q, r) in enumerate(CV.INTERPRETATIONS):
            for iv in range(12):
                self.assertEqual(CV.ROWS[i, (r + iv) % 12], CV.TIER_VALUES[CV.TABLE_B[q][iv]])
            for iv in CV.QUALITIES[q]:
                self.assertEqual(CV.ROWS[i, (r + iv) % 12], 1.0)
        self.assertTrue(np.all(CV.BAND_LO <= CV.ROWS + 1e-12) and np.all(CV.ROWS <= CV.BAND_HI + 1e-12))

    def test_set_mates_share_template_not_rows(self):
        c2 = CV.INTERP_NAMES.index("Csus2")
        g4 = CV.INTERP_NAMES.index("Gsus4")
        self.assertEqual(CV.SET_OF[c2], CV.SET_OF[g4])
        self.assertEqual(CV.SETS.names[CV.SET_OF[c2]], "Csus2/Gsus4")
        self.assertFalse(np.array_equal(CV.ROWS[c2], CV.ROWS[g4]))      # different compatibility rows
        aug = [CV.INTERP_NAMES.index(n) for n in ("C+", "E+", "G#+")]
        self.assertEqual(len({int(CV.SET_OF[i]) for i in aug}), 1)

    def test_table_B_six_corrections(self):
        self.assertEqual(CV.TABLE_B["maj"][6], 2)
        for q in ("sus2", "sus4", "power"):
            self.assertEqual(CV.TABLE_B[q][6], 2)
        self.assertEqual(CV.TABLE_B["dim"][5], 1)
        self.assertEqual(CV.TABLE_B["dim"][8], 1)
        self.assertEqual(CV.TABLE_B["min"][10], 1)
        self.assertEqual(CV.TABLE_B["min7"][2], 1)
        self.assertEqual(CV.TABLE_B["maj7"][5], 2)
        self.assertEqual(CV.TABLE_B["sus2"][11], 2)


class TestKnownChords(unittest.TestCase):
    def test_c_major_tiers(self):
        # over a clean C major: E chord tone, D stable 9th, F 11 tension, F# b5 (Table B: T3), C# clash
        notes = [note(1.0 + 1.2 * i, 1.6 + 1.2 * i, m) for i, m in enumerate((64, 62, 65, 66, 61))]
        out, summ = run(notes, [(0, 8, C_MAJ)])
        exp = [1.0, 2 / 3, 1 / 3, 1 / 3, 0.0]
        for i, e in enumerate(exp):
            self.assertTrue(out[i]["scored"])
            self.assertEqual(out[i]["reference_status"], "SCORED")
            self.assertAlmostEqual(out[i]["harmonic_compatibility"], e, places=2)
            self.assertEqual(out[i]["debug"]["top_interpretations"][0]["chord"], "C")
            self.assertEqual(out[i]["dominant_chord"]["chord"], "C")
            self.assertEqual(out[i]["dominant_chord"]["root"], "C")
        self.assertEqual(out[0]["reason_code"], "T1_CHORD_TONE")
        self.assertEqual(out[1]["reason_code"], "T2_STABLE_EXTENSION")
        self.assertEqual(out[2]["reason_code"], "T3_TENSION")
        self.assertEqual(out[4]["reason_code"], "T4_CLASH")
        for n in out.values():       # the rule band brackets the point (both are sums of the same weights)
            self.assertLessEqual(n["rule_band"][0], n["harmonic_compatibility"] + 1e-12)
            self.assertGreaterEqual(n["rule_band"][1], n["harmonic_compatibility"] - 1e-12)
        self.assertLess(out[0]["chord_identity_spread"], 1e-9)
        self.assertEqual(summ["config"]["method"], "chord_v2")

    def test_minor_and_seventh(self):
        notes = [note(0.5, 1.2, 63), note(4.5, 5.2, 70)]          # Eb over Cm (T1); Bb over C7 (T1)
        out, _ = run(notes, [(0, 4, (0, 3, 7)), (4, 8, (0, 4, 7, 10))])
        self.assertAlmostEqual(out[0]["harmonic_compatibility"], 1.0, places=2)
        self.assertAlmostEqual(out[1]["harmonic_compatibility"], 1.0, places=2)
        self.assertEqual(out[1]["debug"]["top_interpretations"][0]["chord"], "C7")

    def test_weighted_compatibility_sum(self):
        _, s = run([note(1.0, 2.0, 64)], [(0, 8, C_MAJ)], return_arrays=True)
        W, H = s["arrays"]["weights"], s["arrays"]["H"]
        ok = ~np.isnan(W[:, 0])
        with np.errstate(all="ignore"):            # spurious BLAS warnings on some platforms
            ref = W[ok] @ CV.ROWS
        np.testing.assert_allclose(H[ok], ref, atol=1e-12)
        np.testing.assert_allclose(W[ok].sum(1), 1.0, atol=1e-12)
        self.assertTrue(np.all(W[ok] >= 0))

    def test_vocal_never_decides_chord(self):
        # the same accompaniment with different sung notes must give identical per-pc vectors and weights
        a, sa = run([note(1.0, 2.0, 64)], [(0, 8, C_MAJ)], return_arrays=True)
        b, sb = run([note(1.0, 2.0, 61)], [(0, 8, C_MAJ)], return_arrays=True)
        self.assertEqual(a[0]["debug"]["H_all_pitch_classes"], b[0]["debug"]["H_all_pitch_classes"])
        self.assertEqual(a[0]["debug"]["top_interpretations"], b[0]["debug"]["top_interpretations"])
        np.testing.assert_array_equal(sa["arrays"]["weights"], sb["arrays"]["weights"])

    def test_sus_root_ambiguity_is_kept(self):
        # C D G with no bass: Csus2 and Gsus4 have the same template, so both readings keep about half the
        # weight (only the learned transitions separate them, slightly), and the identity spread at A# shows
        # that the two readings disagree (A# is the b7, T2, over Csus2 but the b3, T3, over Gsus4)
        out, s = run([note(2.0, 3.0, 70)], [(0, 8, (0, 2, 7))], return_arrays=True)
        W = s["arrays"]["weights"]
        j = 4
        c2, g4 = CV.INTERP_NAMES.index("Csus2"), CV.INTERP_NAMES.index("Gsus4")
        self.assertLess(abs(W[j, c2] - W[j, g4]), 0.05)
        self.assertGreater(W[j, c2] + W[j, g4], 0.9)
        self.assertGreaterEqual(out[0]["chord_identity_spread"], 1 / 3 - 1e-9)
        self.assertLessEqual(out[0]["rule_band"][0], out[0]["harmonic_compatibility"] + 1e-12)

    def test_bass_resolves_sus_root(self):
        bt = bass_track([(0, 8, 7)], 8.0)                           # G in the bass
        _, s = run([note(2.0, 3.0, 65)], [(0, 8, (0, 2, 7))], bass=bt, return_arrays=True)
        W = s["arrays"]["weights"]
        c2, g4 = CV.INTERP_NAMES.index("Csus2"), CV.INTERP_NAMES.index("Gsus4")
        self.assertGreater(W[4, g4], 2 * W[4, c2])


class TestEvidenceStates(unittest.TestCase):
    def test_flat_chroma_abstains(self):
        t = np.arange(400) * HOP
        c = np.ones((12, t.size))
        out = AX.score_harmonic_fit([note(1.0, 2.0, 64)], c, t, beats(400 * HOP), NO_BASS)
        self.assertFalse(out["notes"][0]["scored"])
        self.assertEqual(out["notes"][0]["reference_status"], "INSUFFICIENT")
        self.assertEqual(out["notes"][0]["reason_code"], "ABSTAIN_UNINFORMATIVE_CHROMA")
        self.assertIsNone(out["summary"]["harmonic_compatibility_index"])
        self.assertTrue(all(not seg["scored"] for seg in out["chord_timeline"]))

    def test_all_zero_chroma_abstains(self):
        t = np.arange(400) * HOP
        out = AX.score_harmonic_fit([note(1.0, 2.0, 64)], np.zeros((12, t.size)), t, beats(400 * HOP),
                                    bass_track([(0, 9, 0)], 9.0))
        self.assertFalse(out["notes"][0]["scored"])                 # a bass-only "chord" is never established

    def test_silent_accompaniment_segments_abstain(self):
        c, t = chroma([(0, 3, C_MAJ), (5, 8, F_MAJ)], 8.0)
        e = np.where((t >= 3) & (t < 5), 0.0, 1.0)
        out = AX.score_harmonic_fit([note(0.5, 1.0, 64), note(3.6, 4.4, 64)], c, t, beats(8.0), NO_BASS,
                                    accompaniment_band_energy=e)
        n = {x["index"]: x for x in out["notes"]}
        self.assertTrue(n[0]["scored"])
        self.assertFalse(n[1]["scored"])
        gap = [s for s in out["chord_timeline"] if 3.0 <= s["start_s"] and s["end_s"] <= 5.0]
        self.assertTrue(gap and all(s["top"] is None for s in gap))
        self.assertGreater(out["diagnostics"]["segments"]["abstained_silent_accompaniment"], 0)

    def test_no_accompaniment_unscored(self):
        c, t = chroma([(0, 8, C_MAJ)], 8.0)
        out = AX.score_harmonic_fit([note(1.0, 2.0, 64)], c, t, beats(8.0), NO_BASS, has_accompaniment=False)
        self.assertIsNone(out["notes"][0]["harmonic_compatibility"])
        self.assertEqual(out["summary"]["status"], AX.STATUS_NO_REFERENCE)
        self.assertEqual(out["notes"][0]["reference_status"], AX.STATUS_NO_REFERENCE)

    def test_nonfinite_or_empty_chroma_unscored(self):
        c, t = chroma([(0, 8, C_MAJ)], 8.0)
        c[0, 5] = np.nan
        out = AX.score_harmonic_fit([note(1.0, 2.0, 64)], c, t, beats(8.0), NO_BASS)
        self.assertIsNone(out["notes"][0]["harmonic_compatibility"])
        self.assertEqual(out["summary"]["status"], AX.STATUS_NO_REFERENCE)
        out = AX.score_harmonic_fit([note(1.0, 2.0, 64)], np.zeros((12, 0)), np.zeros(0), np.zeros(0), NO_BASS)
        self.assertIsNone(out["notes"][0]["harmonic_compatibility"])
        self.assertEqual(out["summary"]["status"], AX.STATUS_NO_REFERENCE)

    def test_no_notes(self):
        c, t = chroma([(0, 8, C_MAJ)], 8.0)
        out = AX.score_harmonic_fit([], c, t, beats(8.0), NO_BASS)
        self.assertEqual(out["notes"], [])
        self.assertIsNone(out["summary"]["harmonic_compatibility_index"])

    def test_diagnostics_never_call_weights_probabilities(self):
        _, s = run([note(1.0, 2.0, 64)], [(0, 8, C_MAJ)])
        self.assertIn("NOT a calibrated probability", s["diagnostics"]["chord_distributions"]["weight_kind"])
        seg = s["chord_timeline"][2]
        self.assertIn("excess_fit_best", seg)
        self.assertEqual(len(seg["top_interpretations"]), AX.TIMELINE_TOP_N)
        self.assertEqual(len(s["diagnostics"]["chord_distributions"]["weights"][2]), 132)


class TestOneBeatAndGaps(unittest.TestCase):
    def test_one_beat_chord_change_is_followed(self):
        # C for 3 s, then one beat of G7, then C again: the one-beat chord must be the top interpretation
        spans = [(0, 3.0, C_MAJ), (3.0, 3.5, (7, 11, 2, 5)), (3.5, 8, C_MAJ)]
        _, s = run([note(3.1, 3.4, 71)], spans)
        seg = [x for x in s["chord_timeline"] if abs(x["start_s"] - 3.0) < 0.05][0]
        self.assertEqual(seg["top"]["chord"], "G7")

    def test_chord_change_across_silence(self):
        c, t = chroma([(0, 3, C_MAJ), (5, 8, F_MAJ)], 8.0)
        e = np.where((t >= 3) & (t < 5), 0.0, 1.0)
        out = AX.score_harmonic_fit([note(1.0, 1.5, 64), note(6.0, 6.5, 69)], c, t, beats(8.0), NO_BASS,
                                    accompaniment_band_energy=e)
        n = {x["index"]: x for x in out["notes"]}
        self.assertEqual(n[0]["dominant_chord"]["chord"], "C")
        self.assertEqual(n[1]["dominant_chord"]["chord"], "F")
        self.assertAlmostEqual(n[1]["harmonic_compatibility"], 1.0, places=2)

    def test_short_uninformative_interval(self):
        # one flat (uninformative) beat inside a C major passage abstains; its neighbours stay C
        c, t = chroma([(0, 8, C_MAJ)], 8.0)
        c[:, (t >= 4.0) & (t < 4.5)] = 1.0
        out = AX.score_harmonic_fit([note(3.6, 3.9, 64), note(4.1, 4.4, 64), note(4.6, 4.9, 64)], c, t, beats(8.0), NO_BASS)
        n = {x["index"]: x for x in out["notes"]}
        self.assertTrue(n[0]["scored"] and n[2]["scored"])
        self.assertFalse(n[1]["scored"])
        self.assertEqual(n[0]["dominant_chord"]["chord"], "C")
        self.assertEqual(n[2]["dominant_chord"]["chord"], "C")


class TestTiming(unittest.TestCase):
    def test_note_crossing_chord_change_is_overlap_weighted(self):
        # E over C (T1) for 0.5 s then over F (maj7 of F: T2) for 0.5 s -> (1 + 2/3) / 2
        out, _ = run([note(1.5, 2.5, 64)], [(0, 2, C_MAJ), (2, 8, F_MAJ)])
        self.assertAlmostEqual(out[0]["harmonic_compatibility"], (1 + 2 / 3) / 2, places=2)

    def test_boundary_note_only_in_one_segment(self):
        out, _ = run([note(2.0, 2.5, 69)], [(0, 2, C_MAJ), (2, 8, F_MAJ)])
        self.assertAlmostEqual(out[0]["harmonic_compatibility"], 1.0, places=2)   # A in F

    def test_no_beats_uses_fixed_grid_and_flags_it(self):
        out, s = run([note(1.0, 1.5, 64)], [(0, 8, C_MAJ)], beat_times=np.zeros(0))
        self.assertEqual(s["diagnostics"]["beats"]["grid"], "fixed_0.5s_no_beats")
        self.assertEqual(s["diagnostics"]["beats"]["extrapolated_time_share"], 1.0)
        self.assertAlmostEqual(out[0]["harmonic_compatibility"], 1.0, places=2)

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
            self.assertAlmostEqual(out[i]["harmonic_compatibility"], 1.0, places=2)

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
            AX.score_harmonic_fit([bad], c, t, beats(8.0), NO_BASS)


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
        self.assertAlmostEqual(n["harmonic_compatibility"], 1 / 3, places=2)
        self.assertAlmostEqual(n["context"]["adjusted"], 2 / 3, places=9)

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
        self.assertAlmostEqual(n["harmonic_compatibility"], 1 / 3, places=2)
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
        self.assertAlmostEqual(out[1]["harmonic_compatibility"], 1 / 3, places=2)   # instantaneous score unaffected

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
        e = beat_segments(t, b)
        d = AX.beat_diagnostics(t, b, 50.0, e, np.array([1.0]), np.array([2.0]))
        self.assertTrue(d["tempo_outside_typical_range"])
        self.assertEqual(d["internal_gaps"], 0)




if __name__ == "__main__":
    unittest.main()
