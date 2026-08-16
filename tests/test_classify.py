"""Controls for the classifier.

A classifier can be perfectly self consistent and still be labelling noise. The only way to find
that out is to hand it fields whose answer is known before it runs. Four are synthetic, built to
have exactly one right answer, and one is a real simulation at a parameter pair whose regime is not
in dispute.
"""

from __future__ import annotations

import unittest

import numpy as np

from rdpress.classify import (SPOT_CIRCULARITY, STRIPE_ANISOTROPY, classify, classify_field,
                              feature_mask, label_components, shape_stats, spectrum_stats)
from rdpress.gs import Params, simulate


def disc_lattice(size: int = 96, pitch: int = 12, radius: float = 3.4) -> np.ndarray:
    """A square lattice of round blobs. Round by construction, so it must classify as spots."""
    field = np.zeros((size, size))
    yy, xx = np.mgrid[0:size, 0:size]
    for cy in range(pitch // 2, size, pitch):
        for cx in range(pitch // 2, size, pitch):
            d2 = (yy - cy) ** 2 + (xx - cx) ** 2
            field = np.maximum(field, 0.4 * np.exp(-d2 / (2 * radius ** 2)))
    return field


def grating(size: int = 96, wavelength: int = 12) -> np.ndarray:
    """A sine grating along one axis. One direction, so it must classify as stripes."""
    yy, _ = np.mgrid[0:size, 0:size]
    return 0.2 + 0.18 * np.sin(2 * np.pi * yy / wavelength)


def labyrinth(size: int = 96, wavelength: int = 10, seed: int = 7) -> np.ndarray:
    """Band pass filtered noise: worm shaped and with no preferred direction, so maze."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(size, size))
    spectrum = np.fft.fftshift(np.fft.fft2(noise))
    yy, xx = np.mgrid[0:size, 0:size]
    radius = np.sqrt((yy - size // 2) ** 2 + (xx - size // 2) ** 2)
    target = size / wavelength
    spectrum *= np.exp(-((radius - target) ** 2) / (2 * 1.4 ** 2))
    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum)))
    filtered -= filtered.min()
    return 0.4 * filtered / filtered.max()


class ControlFields(unittest.TestCase):
    def test_a_dead_field_is_dead(self):
        """The control the whole classifier rests on. No V anywhere is the definition of dead."""
        self.assertEqual(classify_field(np.zeros((96, 96))).label, "dead")

    def test_a_nearly_dead_field_is_still_dead(self):
        """Exponential decay leaves a trace rather than an exact zero, and that is still dead."""
        rng = np.random.default_rng(1)
        field = rng.uniform(0.0, 0.004, (96, 96))
        self.assertEqual(classify_field(field).label, "dead")

    def test_a_flat_live_field_is_uniform(self):
        field = np.full((96, 96), 0.31) + np.random.default_rng(2).uniform(-0.002, 0.002, (96, 96))
        self.assertEqual(classify_field(field).label, "uniform")

    def test_a_lattice_of_discs_is_spots(self):
        metrics = classify_field(disc_lattice())
        self.assertEqual(metrics.label, "spots")
        self.assertGreaterEqual(metrics.circularity, SPOT_CIRCULARITY)

    def test_a_lattice_of_holes_is_also_spots(self):
        """The minority phase rule. Inverting a spot field must not change what it is."""
        metrics = classify_field(0.4 - disc_lattice())
        self.assertEqual(metrics.label, "spots")
        self.assertGreater(metrics.coverage, 0.5)

    def test_a_grating_is_stripes(self):
        metrics = classify_field(grating())
        self.assertEqual(metrics.label, "stripes")
        self.assertGreaterEqual(metrics.anisotropy, STRIPE_ANISOTROPY)

    def test_isotropic_worms_are_a_maze(self):
        metrics = classify_field(labyrinth())
        self.assertEqual(metrics.label, "maze")
        self.assertLess(metrics.anisotropy, STRIPE_ANISOTROPY)
        self.assertLess(metrics.circularity, SPOT_CIRCULARITY)

    def test_a_moving_field_is_not_settled(self):
        """The same field, declared to have moved a lot in the last window, is chaos."""
        field = labyrinth()
        other = labyrinth(seed=99)
        metrics = classify_field(field, v_earlier=other, residual=0.5)
        self.assertFalse(metrics.settled)
        self.assertEqual(metrics.label, "chaos")


class SimulatedControl(unittest.TestCase):
    def test_a_known_spot_regime_comes_back_spots(self):
        """F=0.030, k=0.062 is the textbook stable spot regime and it has to land there.

        The synthetic controls prove the metrics measure what they claim on ideal input. This one
        proves the pipeline from parameters through the integrator to the label does not lose it.
        """
        run = simulate(Params(0.030, 0.062), size=64, steps=40_000, seed=0, window=2_000)
        metrics = classify(run)
        self.assertEqual(metrics.label, "spots")
        self.assertTrue(metrics.settled)
        self.assertGreater(metrics.components, 8)

    def test_a_known_dead_regime_comes_back_dead(self):
        run = simulate(Params(0.010, 0.070), size=64, steps=20_000, seed=0, window=2_000)
        self.assertEqual(classify(run).label, "dead")


class Components(unittest.TestCase):
    def test_a_blob_across_the_seam_is_one_component(self):
        mask = np.zeros((32, 32), dtype=bool)
        mask[15:18, 30:] = True
        mask[15:18, :2] = True
        _, count = label_components(mask)
        self.assertEqual(count, 1)

    def test_two_separate_blobs_are_two(self):
        mask = np.zeros((32, 32), dtype=bool)
        mask[4:8, 4:8] = True
        mask[20:24, 20:24] = True
        _, count = label_components(mask)
        self.assertEqual(count, 2)

    def test_a_disc_measures_near_the_discrete_circularity(self):
        """A pixel disc measures about 0.62, not 1.0, because its perimeter is counted in edges."""
        yy, xx = np.mgrid[0:64, 0:64]
        mask = ((yy - 32) ** 2 + (xx - 32) ** 2) <= 100
        count, circ = shape_stats(mask)
        self.assertEqual(count, 1)
        self.assertGreater(circ, 0.5)
        self.assertLess(circ, 0.8)

    def test_a_bar_measures_far_below_a_disc(self):
        mask = np.zeros((64, 64), dtype=bool)
        mask[30:33, 4:60] = True
        _, circ = shape_stats(mask)
        self.assertLess(circ, 0.25)

    def test_specks_do_not_outvote_the_shape_that_holds_the_area(self):
        """The reason `shape_stats` weights by area, as a measurement rather than a comment.

        Every other test here uses a single component, where weighting by area and taking a plain
        mean give the same answer, so none of them could tell the two apart. The sabotage suite
        found that: replacing the weighted mean with a plain one changed no test.

        One long worm plus a scatter of single pixel specks is the case the weighting exists for.
        A single pixel has area 1 and a 4 edge perimeter, so it scores 4*pi/16, about 0.79, and it
        is perfectly round as far as the formula is concerned. Take a plain mean and 105 specks
        outvote the worm that holds most of the ink, the field measures about 0.78, and it lands
        above SPOT_CIRCULARITY: a field of worms would be classified as spots.
        """
        mask = np.zeros((64, 64), dtype=bool)
        mask[30:33, 4:60] = True
        for y in range(2, 28, 4):
            for x in range(2, 62, 4):
                mask[y, x] = True

        count, weighted = shape_stats(mask)
        self.assertGreater(count, 50, "the specks did not survive as separate components")
        self.assertLess(weighted, SPOT_CIRCULARITY,
                        f"a worm buried in specks measured {weighted:.3f} and would be called "
                        f"spots")

        labels, n = label_components(mask)
        areas = np.bincount(labels.reshape(-1), minlength=n + 1)[1:]
        self.assertGreater(areas.max(), 100, "the worm is not the component holding the area")
        # And the plain mean really would get it wrong, so the assertion above is not vacuous.
        perims = np.zeros(n + 1, dtype=np.int64)
        for axis in (0, 1):
            for shift in (1, -1):
                perims += np.bincount(labels[mask & ~np.roll(mask, shift, axis)],
                                      minlength=n + 1)
        perims = perims[1:]
        circ = np.zeros(n, dtype=np.float64)
        good = perims > 0
        circ[good] = 4.0 * np.pi * areas[good] / (perims[good].astype(np.float64) ** 2)
        self.assertGreater(np.clip(circ, 0.0, 1.0).mean(), SPOT_CIRCULARITY,
                           "the plain mean agreed with the weighted one, so this fixture does "
                           "not distinguish them and the test proves nothing")

    def test_the_minority_phase_is_the_one_measured(self):
        field = np.zeros((64, 64))
        field[20:44, 20:44] = 1.0
        mask, coverage = feature_mask(field)
        self.assertLess(coverage, 0.5)
        self.assertTrue(mask[32, 32])
        flipped, coverage = feature_mask(-field)
        self.assertGreater(coverage, 0.5)
        self.assertTrue(flipped[32, 32])


class Spectrum(unittest.TestCase):
    def test_a_grating_reads_its_own_wavelength(self):
        wavelength, order = spectrum_stats(grating(96, 12))
        self.assertAlmostEqual(wavelength, 12.0, delta=0.6)
        self.assertGreater(order, 0.9)

    def test_a_square_lattice_is_not_oriented(self):
        """Two axes at ninety degrees cancel under doubled angles, as a spot lattice should."""
        _, order = spectrum_stats(disc_lattice())
        self.assertLess(order, 0.35)

    def test_a_flat_field_has_no_spectrum(self):
        self.assertEqual(spectrum_stats(np.zeros((32, 32))), (0.0, 0.0))

    def test_the_box_scale_does_not_win_the_peak(self):
        """`radial[:2] = 0.0` is guard code, and this is what makes it load bearing.

        No field the sweep actually produces puts its largest radial power in bin 1, so removing
        that line moves no published number: the sabotage suite scores it as a dormant guard.
        Dormant is not the same as unnecessary. Bin 1 is one cycle across the whole box, which is
        a statement about the frame rather than about the pattern, and any field carrying a slow
        gradient or a slight overall drift puts power there.

        So the case is constructed instead of waited for: stripes at wavelength 8 under a single
        box-wide cycle six times their amplitude. With the line, this reads 8, the pattern that is
        actually there. Without it, it reads 64, which is just the width of the image.
        """
        size = 64
        _, xx = np.mgrid[0:size, 0:size]
        stripes = np.sin(2.0 * np.pi * xx / 8.0)
        box_wide = 6.0 * np.sin(2.0 * np.pi * xx / float(size))

        wavelength, _ = spectrum_stats(stripes + box_wide)
        self.assertAlmostEqual(wavelength, 8.0, delta=0.6)
        self.assertLess(wavelength, size / 2.0,
                        f"the peak landed at {wavelength:.1f}, which is the box and not a pattern")


if __name__ == "__main__":
    unittest.main()
