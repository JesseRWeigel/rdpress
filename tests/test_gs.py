"""The integrator: deterministic given its seed, and honest about whether it settled."""

from __future__ import annotations

import unittest

import numpy as np

from rdpress.gs import (FLUSH_BELOW, Params, Run, as_shape, laplacian, seed_fields, simulate)


class Rates(unittest.TestCase):
    def test_a_rate_outside_the_range_is_refused(self):
        with self.assertRaises(ValueError):
            Params(0.5, 0.06)
        with self.assertRaises(ValueError):
            Params(0.03, -0.01)

    def test_the_label_is_stable_text(self):
        self.assertEqual(Params(0.03, 0.062).label, "F0.0300_k0.0620")


class Shapes(unittest.TestCase):
    def test_an_integer_means_a_square(self):
        self.assertEqual(as_shape(64), (64, 64))

    def test_a_pair_means_rows_then_columns(self):
        self.assertEqual(as_shape((48, 96)), (48, 96))

    def test_a_grid_too_small_to_hold_a_pattern_is_refused(self):
        with self.assertRaises(ValueError):
            as_shape(16)

    def test_a_rectangular_run_keeps_its_shape(self):
        run = simulate(Params(0.03, 0.062), size=(48, 64), steps=400, seed=0, window=100)
        self.assertEqual(run.v.shape, (48, 64))


class Laplacian(unittest.TestCase):
    def test_a_constant_field_has_no_curvature(self):
        self.assertTrue(np.allclose(laplacian(np.full((16, 16), 3.5)), 0.0))

    def test_the_stencil_wraps(self):
        """A single cell at the corner must see its neighbours across the seam."""
        field = np.zeros((8, 8))
        field[0, 0] = 1.0
        result = laplacian(field)
        self.assertAlmostEqual(result[0, 0], -4.0)
        self.assertAlmostEqual(result[7, 0], 1.0)
        self.assertAlmostEqual(result[0, 7], 1.0)


class Determinism(unittest.TestCase):
    def test_the_same_seed_gives_the_same_array(self):
        a = simulate(Params(0.03, 0.062), size=48, steps=2_000, seed=11, window=500)
        b = simulate(Params(0.03, 0.062), size=48, steps=2_000, seed=11, window=500)
        self.assertTrue(np.array_equal(a.v, b.v))
        self.assertTrue(np.array_equal(a.u, b.u))
        self.assertEqual(a.residual, b.residual)

    def test_a_different_seed_gives_a_different_array(self):
        a = simulate(Params(0.03, 0.062), size=48, steps=2_000, seed=11, window=500)
        b = simulate(Params(0.03, 0.062), size=48, steps=2_000, seed=12, window=500)
        self.assertFalse(np.array_equal(a.v, b.v))

    def test_a_different_rate_gives_a_different_array(self):
        a = simulate(Params(0.030, 0.062), size=48, steps=2_000, seed=11, window=500)
        b = simulate(Params(0.031, 0.062), size=48, steps=2_000, seed=11, window=500)
        self.assertFalse(np.array_equal(a.v, b.v))

    def test_the_seeded_start_is_reproducible_and_seed_dependent(self):
        u1, v1 = seed_fields(64, 3)
        u2, v2 = seed_fields(64, 3)
        u3, _ = seed_fields(64, 4)
        self.assertTrue(np.array_equal(u1, u2) and np.array_equal(v1, v2))
        self.assertFalse(np.array_equal(u1, u3))


class Settling(unittest.TestCase):
    def test_a_still_field_is_settled(self):
        field = np.zeros((16, 16))
        field[4:8, 4:8] = 0.4
        run = Run(Params(0.03, 0.062), (16, 16), 0, 0, field, np.ones_like(field),
                  field, 1, 0.0, [])
        self.assertTrue(run.settled)
        self.assertEqual(run.rel_residual, 0.0)

    def test_a_moving_field_is_not_settled(self):
        field = np.zeros((16, 16))
        field[4:8, 4:8] = 0.4
        run = Run(Params(0.03, 0.062), (16, 16), 0, 0, field, np.ones_like(field),
                  field, 1, 0.5, [])
        self.assertFalse(run.settled)

    def test_the_residual_is_relative_to_the_amplitude(self):
        """A faint pattern and a strong one moving by the same fraction are equally settled."""
        faint = np.zeros((16, 16))
        faint[4:8, 4:8] = 0.04
        strong = faint * 10
        faint_run = Run(Params(0.03, 0.062), (16, 16), 0, 0, faint, np.ones_like(faint),
                        faint, 1, 0.001, [])
        strong_run = Run(Params(0.03, 0.062), (16, 16), 0, 0, strong, np.ones_like(strong),
                         strong, 1, 0.01, [])
        self.assertAlmostEqual(faint_run.rel_residual, strong_run.rel_residual, places=9)

    def test_a_settled_run_reports_it_and_a_churning_one_does_not(self):
        """At 48 squared the churning pair settles, because the box is smaller than the churn.

        That is a real property of the system rather than a quirk of the test, and it is the
        reason the sweep runs at 96: a domain too small to hold the motion reports peace.
        """
        settled = simulate(Params(0.030, 0.062), size=64, steps=40_000, seed=0, window=2_000)
        churning = simulate(Params(0.026, 0.051), size=64, steps=40_000, seed=0, window=2_000)
        self.assertTrue(settled.settled)
        self.assertFalse(churning.settled)

    def test_a_window_longer_than_half_the_run_is_refused(self):
        with self.assertRaises(ValueError):
            simulate(Params(0.03, 0.062), size=48, steps=100, seed=0, window=500)


class Flush(unittest.TestCase):
    def test_a_dying_field_reaches_exact_zero(self):
        """Without the flush these cells sit in the subnormal range and the arithmetic crawls."""
        run = simulate(Params(0.010, 0.070), size=48, steps=20_000, seed=0, window=2_000)
        self.assertEqual(float(run.v.max()), 0.0)

    def test_the_flush_threshold_is_far_below_anything_physical(self):
        self.assertLess(FLUSH_BELOW, 1e-20)


class History(unittest.TestCase):
    def test_every_checkpoint_is_recorded(self):
        run = simulate(Params(0.03, 0.062), size=48, steps=2_000, seed=0, window=500)
        self.assertEqual([h["step"] for h in run.history], [500, 1000, 1500, 2000])


if __name__ == "__main__":
    unittest.main()
