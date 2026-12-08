"""Frequency-norm checks against analytic and independently sampled systems."""

import unittest

import numpy as np
import scipy.sparse as sp
from numpy.testing import assert_allclose

from helpers import balancing, fdm_2d_poisson, hinf_norm


class HinfNormTests(unittest.TestCase):
    def test_first_order_analytic_gain(self):
        # G(s) = 6/(s+2); the sampled peak is at omega = 1e-5.
        sampled = hinf_norm([[-2.]], [[3.]], [[2.]], 31)
        self.assertIsInstance(sampled, float)
        assert_allclose(sampled, 6 / np.sqrt(4 + 1e-10), rtol=1e-13)

    def test_mimo_uses_spectral_norm_not_frobenius_norm(self):
        # The largest channel gain is 4/2, rather than sqrt(3**2+4**2)/2.
        A, B, C = -2 * np.eye(2), np.diag([3., 4.]), np.eye(2)
        expected = 4 / np.sqrt(4 + 1e-10)
        for representation in (np.asarray, sp.csr_matrix, sp.csc_array):
            with self.subTest(representation=representation):
                assert_allclose(hinf_norm(representation(A), representation(B),
                                          representation(C), 31), expected)

    def test_matches_independent_two_sided_mimo_sampling(self):
        A = np.array([[-1., 4.], [-3., -2.]])
        B = np.array([[1., 2., 0.], [0., 1., 3.]])
        C = np.array([[2., 1.], [1., -1.]])
        positive = np.logspace(-5, 5, 71)
        frequencies = np.concatenate((-positive[::-1], positive))
        X = np.linalg.solve(1j * frequencies[:, None, None] * np.eye(2) - A,
                            np.broadcast_to(B, (len(frequencies), 2, 3)))
        expected = np.linalg.svd(C @ X, compute_uv=False)[:, 0].max()
        assert_allclose(hinf_norm(A, B, C, 71), expected, rtol=1e-13)
        assert_allclose(hinf_norm(sp.csr_matrix(A), B, C, 71), expected,
                        rtol=1e-13)

    def test_resonance_away_from_zero_and_grid_refinement(self):
        # G(s) = 1/(s**2 + 0.2*s + 100), peak near omega = 10.
        A = np.array([[0., 1.], [-100., -0.2]])
        B, C = np.array([[0.], [1.]]), np.array([[1., 0.]])
        exact = 1 / (2 * 0.01 * 100 * np.sqrt(1 - 0.01**2))
        coarse = hinf_norm(A, B, C, 8)
        refined = hinf_norm(A, B, C, 1001)
        self.assertGreater(refined, 10 * coarse)
        self.assertLessEqual(refined, exact)
        assert_allclose(refined, exact, rtol=1e-4)

    def test_complex_system_checks_negative_frequencies(self):
        # Peak at omega = -10, absent from the positive half-axis.
        A = np.array([[-1. - 10j]])
        for system in (A, sp.csr_matrix(A)):
            assert_allclose(hinf_norm(system, np.ones((1, 1)),
                                      np.ones((1, 1)), 11), 1.)

    def test_zero_transfer_and_empty_balanced_realization(self):
        self.assertEqual(hinf_norm(-np.eye(2), np.zeros((2, 1)),
                                   np.eye(2), 5), 0.)
        self.assertEqual(hinf_norm(np.empty((0, 0)), np.empty((0, 1)),
                                   np.empty((2, 0)), 5), 0.)

    def test_heat_error_system_obeys_balanced_truncation_bound(self):
        A, B, C, *_ = fdm_2d_poisson(3)
        Ab, Bb, Cb, sigma = balancing(A, B, C, 1e-14)
        r = 2
        Ae = sp.block_diag([A, Ab[:r, :r]], format="csr")
        Be = np.vstack([B, Bb[:r]])
        Ce = np.hstack([C, -Cb[:, :r]])
        error = hinf_norm(Ae, Be, Ce, 101)
        self.assertGreater(error, 0.)
        self.assertLessEqual(error, 2 * sigma[r:].sum() + 1e-12)

    def test_invalid_sample_counts_and_shapes(self):
        for count in (0, -1, 2.5, True, np.bool_(False)):
            with self.subTest(count=count), self.assertRaises(ValueError):
                hinf_norm([[-1.]], [[1.]], [[1.]], count)
        for A, B, C in ((np.ones((2, 3)), np.ones((2, 1)), np.ones((1, 2))),
                        (-np.eye(2), np.ones((1, 1)), np.ones((1, 2))),
                        (-np.eye(2), np.ones((2, 1)), np.ones((1, 3))),
                        (-np.eye(2), np.ones(2), np.ones((1, 2))),
                        ([[-1.]], [[np.nan]], [[1.]])):
            with self.subTest(A=A, B=B, C=C), self.assertRaises(ValueError):
                hinf_norm(A, B, C, 5)


if __name__ == "__main__":
    unittest.main()
