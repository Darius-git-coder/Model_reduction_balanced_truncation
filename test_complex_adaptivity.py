"""Checks for the heterogeneous pulse experiment, independent of timings."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from complex_adaptivity import (TF, PULSES, heat_system, schedule,
                                exact_reference, integrate, evaluate)


class ComplexAdaptivityTests(unittest.TestCase):
    def test_operator_and_input_energy(self):
        A, B, *_ = heat_system(5)
        assert_allclose(A.toarray(), A.toarray().T)
        self.assertLess(np.linalg.eigvalsh(A.toarray()).max(), 0)
        self.assertEqual(B.shape, (25, 4))
        from_segments = sum((right-left)*np.dot(u, u) for left, right, u in schedule())
        from_pulses = sum((end-start)*np.dot(u, u) for start, end, u in PULSES)
        self.assertAlmostEqual(from_segments, from_pulses)

    def test_reference_matches_independent_segmentwise_integration(self):
        A, B, *_ = heat_system(3)
        times = np.array([0., .3025, .305, 1., 2.01, 8.1, 8.405, 24.1, TF])
        exact, _ = exact_reference(A, B, times, symmetric=True)
        state = np.zeros(9)
        for left, right, u in schedule():
            result = solve_ivp(lambda t, x: A @ x+B @ u, (left, right), state,
                               method="DOP853", rtol=1e-11, atol=1e-13, dense_output=True)
            indices = np.flatnonzero((times >= left) & (times <= right))
            if len(indices):
                assert_allclose(exact[:, indices], result.sol(times[indices]), atol=1e-10)
            state = result.y[:, -1]

    def test_no_step_crosses_source_jumps_and_work_counts(self):
        A, B, *_ = heat_system(3)
        result = integrate(A, B, rtol=.01)
        for start, end, _ in PULSES:
            self.assertTrue(np.any(result["times"] == start))
            self.assertTrue(np.any(result["times"] == end))
        self.assertEqual(result["solves"], 3*(result["accepted"]+result["rejected"]))
        self.assertEqual(result["times"][-1], TF)
        self.assertTrue(np.all(np.diff(result["times"]) > 0))

    def test_qr_output_norm_preserves_controller_decisions(self):
        A, B, *_ = heat_system(3)
        A = A.toarray()
        plain = integrate(A, B, rtol=.01)
        identity = integrate(A, B, rtol=.01, C=np.eye(9))
        assert_allclose(plain["times"], identity["times"])
        assert_allclose(plain["states"], identity["states"])

    def test_fixed_step_refinement_reduces_time_error(self):
        A, B, *_ = heat_system(3)
        times = np.linspace(0, TF, 101)
        exact, _ = exact_reference(A, B, times, symmetric=True)
        errors = []
        for dt in (.1, .025):
            result = integrate(A, B, dt=dt)
            errors.append(np.max(np.abs(evaluate(result, times, None)-exact)))
        self.assertLess(errors[1], errors[0]/2)

    def test_dyadic_steps_reuse_factors_without_missing_pulses(self):
        A, B, *_ = heat_system(3)
        adaptive = integrate(A, B, rtol=.003)
        cached = integrate(A, B, rtol=.003, dyadic=True)
        self.assertLess(cached["factorizations"], adaptive["factorizations"]/2)
        self.assertEqual(cached["solves"], 3*(cached["accepted"]+cached["rejected"]))
        times = np.array([.305, 2.025, 8.15, 8.41, 24.4, TF])
        exact, _ = exact_reference(A, B, times, symmetric=True)
        error = np.linalg.norm(evaluate(cached, times, None)-exact)
        self.assertLess(error/np.linalg.norm(exact), .03)


if __name__ == "__main__":
    unittest.main()
