"""Unit tests for backend/chord_hmm.py: forward-backward, transitions artifact, emissions, inference outputs."""

from __future__ import annotations

import itertools
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chord_hmm as CH  # noqa: E402
import chord_vocabulary as CV  # noqa: E402

NB = lambda n: (np.full((n, 12), 1 / 12), np.zeros(n))  # noqa: E731  (no bass)


def brute_force_marginals(L, A_switch, p):
    """Exact posterior marginals by enumerating every state path (small cases only)."""
    n, S = L.shape
    T = p * np.eye(S) + (1 - p) * A_switch
    post = np.zeros((n, S))
    for path in itertools.product(range(S), repeat=n):
        w = (1 / S) * L[0, path[0]]
        for t in range(1, n):
            w *= T[path[t - 1], path[t]] * L[t, path[t]]
        for t, s in enumerate(path):
            post[t, s] += w
    return post / post.sum(1, keepdims=True)


class TestForwardBackward(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for S, n in ((2, 3), (3, 5), (4, 4)):
            L = rng.random((n, S)) + 0.01
            A = rng.random((S, S))
            np.fill_diagonal(A, 0)
            A /= A.sum(1, keepdims=True)
            for p in (0.0, 0.5, 0.9):
                got = CH.forward_backward(L, A, np.full(n, p))
                np.testing.assert_allclose(got, brute_force_marginals(L, A, p), atol=1e-12)

    def test_hand_calculated_two_state(self):
        # two states, p_stay 0.5, switch = the other state -> transition matrix all 0.5: marginals = normalized emissions
        L = np.array([[0.9, 0.1], [0.2, 0.8]])
        got = CH.forward_backward(L, np.array([[0.0, 1.0], [1.0, 0.0]]), np.full(2, 0.5))
        np.testing.assert_allclose(got, L / L.sum(1, keepdims=True), atol=1e-15)

    def test_empty_single_and_long(self):
        A = CH.load_transitions()
        self.assertEqual(CH.forward_backward(np.zeros((0, CV.NI)), A, np.zeros(0)).shape, (0, CV.NI))
        r = CH.infer(np.eye(12)[[0]] + np.eye(12)[[4]] + np.eye(12)[[7]], *NB(1))
        self.assertAlmostEqual(float(np.nansum(r.weights)), 1.0)
        self.assertEqual(CV.INTERP_NAMES[int(np.nanargmax(r.weights[0]))], "C")
        V = np.random.default_rng(1).random((5000, 12))               # long sequence: stable, normalized
        r = CH.infer(V, *NB(5000))
        ok = ~r.abstained
        self.assertGreater(ok.sum(), 4000)
        self.assertTrue(np.all(np.isfinite(r.weights[ok])) and np.allclose(r.weights[ok].sum(1), 1.0))

    def test_extreme_emissions_are_stable(self):
        V = np.zeros((4, 12))
        V[:, [0, 4, 7]] = 1e6
        b = np.zeros((4, 12))
        b[:, 0] = 1
        r = CH.infer(V, b, np.ones(4))
        self.assertTrue(np.all(np.isfinite(r.weights)))


class TestTransitions(unittest.TestCase):
    def test_normalized_zero_diagonal_rotation_invariant(self):
        A = CH.load_transitions()
        self.assertEqual(A.shape, (132, 132))
        np.testing.assert_allclose(A.sum(1), 1.0, atol=1e-12)
        self.assertTrue(np.all(np.diag(A) == 0) and np.all(A >= 0))
        c, g7, d, a7 = (CV.INTERP_NAMES.index(x) for x in ("C", "G7", "D", "A7"))
        self.assertAlmostEqual(A[c, g7], A[d, a7], places=15)          # same quality pair, same interval
        self.assertFalse(A.flags.writeable)

    def test_artifact_integrity(self):
        info = CH.transitions_info()
        self.assertEqual(info["version"], CH.TRANSITIONS_VERSION)
        self.assertGreater(info["n_changes"], 1000)
        tmp = Path(tempfile.mkdtemp())
        try:
            art = json.loads(CH.TRANSITIONS_PATH.read_text())
            art["counts"][0][5][7] += 1                                    # tampered
            (tmp / "tampered.json").write_text(json.dumps(art))
            with self.assertRaises(CH.Axis1ModelUnavailable):
                CH.load_transitions(str(tmp / "tampered.json"))
            with self.assertRaises(CH.Axis1ModelUnavailable):
                CH.load_transitions(str(tmp / "missing.json"))
            art = json.loads(CH.TRANSITIONS_PATH.read_text())
            art["version"] = "0.0.1"
            (tmp / "version.json").write_text(json.dumps(art))
            with self.assertRaises(CH.Axis1ModelUnavailable):
                CH.load_transitions(str(tmp / "version.json"))
            (tmp / "garbage.json").write_text("{not json")
            with self.assertRaises(CH.Axis1ModelUnavailable):
                CH.load_transitions(str(tmp / "garbage.json"))
        finally:
            shutil.rmtree(tmp)

    def test_switch_matrix_reconstruction(self):
        art = json.loads(CH.TRANSITIONS_PATH.read_text())
        self.assertFalse(art["counts_are_smoothed"])
        A = CH.switch_matrix(np.asarray(art["counts"]), art["smoothing"])
        np.testing.assert_array_equal(A, CH.load_transitions())


class TestInference(unittest.TestCase):
    def test_outputs_consistent(self):
        V = np.zeros((8, 12))
        V[:4, [0, 4, 7]] = 1
        V[4:, [5, 9, 0]] = 1
        r = CH.infer(V, *NB(8))
        np.testing.assert_allclose(r.weights.sum(1), 1.0, atol=1e-12)
        np.testing.assert_allclose(r.set_weights.sum(1), 1.0, atol=1e-12)
        np.testing.assert_allclose(r.root_weights.sum(1), 1.0, atol=1e-12)
        self.assertTrue(np.all(r.band_lo <= r.H + 1e-12) and np.all(r.H <= r.band_hi + 1e-12))
        self.assertEqual(CV.INTERP_NAMES[int(np.argmax(r.weights[1]))], "C")
        self.assertEqual(CV.INTERP_NAMES[int(np.argmax(r.weights[6]))], "F")

    def test_uninformative_segment_is_flat_then_masked(self):
        V = np.zeros((5, 12))
        V[:, [0, 4, 7]] = 1
        V[2] = 1.0                                                      # flat: informativeness 0
        r = CH.infer(V, *NB(5))
        self.assertTrue(r.abstained[2] and not r.abstained[1])
        self.assertTrue(np.all(np.isnan(r.weights[2])) and np.all(np.isnan(r.H[2])))
        self.assertFalse(np.any(np.isnan(r.weights[[0, 1, 3, 4]])))

    def test_set_mates_share_acoustic_score(self):
        v = np.zeros((1, 12))
        v[0, [0, 2, 7]] = 1
        A = CH.cosine_scores(v)[0]
        self.assertEqual(A[CV.INTERP_NAMES.index("Csus2")], A[CV.INTERP_NAMES.index("Gsus4")])
        self.assertAlmostEqual(A[CV.INTERP_NAMES.index("Csus2")], 1.0)


if __name__ == "__main__":
    unittest.main()
