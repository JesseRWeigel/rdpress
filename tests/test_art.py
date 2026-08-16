"""Composition: the order of operations that keeps the coverage limit true by construction."""

from __future__ import annotations

import unittest

import numpy as np

from rdpress.art import (LEVELS, MIN_TYPE_PX, compose, draw_plate, find_font,
                         fit_font, grid_for, plate_box, plate_masks, quantise, ramp_image)
from PIL import Image, ImageFont

from rdpress.posters import PLAN, POSTER_DPI, POSTER_SIZE, caption

from rdpress.ink import PAPER, RAMPS, RICH_BLACK, get
from rdpress.press import ink_percent
from rdpress.spec import MAX_TAC, parse_size


class Grid(unittest.TestCase):
    def test_the_grid_takes_the_canvas_aspect(self):
        sheet = parse_size("11x14")
        rows, cols = grid_for(sheet, 144)
        self.assertEqual(rows, 144)
        width, height = sheet.size
        self.assertAlmostEqual(cols / rows, width / height, delta=0.02)

    def test_a_landscape_sheet_puts_the_long_side_across(self):
        rows, cols = grid_for(parse_size("14x11"), 144)
        self.assertEqual(cols, 144)
        self.assertLess(rows, cols)


class Quantise(unittest.TestCase):
    def test_a_flat_field_quantises_to_nothing(self):
        self.assertTrue(np.array_equal(quantise(np.full((16, 16), 0.3)),
                                       np.zeros((16, 16), dtype=np.uint8)))

    def test_the_percentile_ends_map_to_the_ends_of_the_ramp(self):
        field = np.linspace(0.0, 1.0, 10_000).reshape(100, 100)
        levels = quantise(field)
        self.assertEqual(levels.min(), 0)
        self.assertEqual(levels.max(), LEVELS - 1)

    def test_one_outlying_cell_does_not_set_the_whole_scale(self):
        """Raw min and max would flatten everything else into the bottom of the ramp."""
        field = np.full((64, 64), 0.2)
        field[:32] = 0.3
        field[0, 0] = 900.0
        levels = quantise(field)
        self.assertEqual(levels.max(), LEVELS - 1)
        self.assertGreater(int(np.count_nonzero(levels == LEVELS - 1)), 500)

    def test_quantising_is_reproducible(self):
        rng = np.random.default_rng(4)
        field = rng.random((64, 64))
        self.assertTrue(np.array_equal(quantise(field), quantise(field)))


class RampImage(unittest.TestCase):
    def test_every_pixel_obeys_the_coverage_limit(self):
        """Resample the scalar, then look up the ink. The filter cannot break the limit."""
        rng = np.random.default_rng(5)
        levels = rng.integers(0, LEVELS, (48, 40), dtype=np.uint8)
        for name in RAMPS:
            image = ramp_image(levels, (200, 240), get(name))
            self.assertLessEqual(int(ink_percent(image).max()), MAX_TAC, name)

    def test_the_image_comes_out_cmyk_at_the_size_asked_for(self):
        levels = np.zeros((32, 32), dtype=np.uint8)
        image = ramp_image(levels, (128, 160), get("ferric"))
        self.assertEqual(image.mode, "CMYK")
        self.assertEqual(image.size, (128, 160))

    def test_a_field_at_zero_prints_as_bare_paper(self):
        levels = np.zeros((32, 32), dtype=np.uint8)
        image = ramp_image(levels, (64, 64), get("ferric"))
        self.assertEqual(int(ink_percent(image).max()), 0)


class Plate(unittest.TestCase):
    def test_the_plate_sits_inside_the_safe_area(self):
        for size in ("11x14", "4x5", "24x36"):
            sheet = parse_size(size)
            sl, st, sr, sb = sheet.safe_box
            pl, pt, pr, pb = plate_box(sheet)
            self.assertTrue(sl <= pl and st <= pt and pr <= sr and pb <= sb, size)

    def test_the_plate_changes_the_pixels_it_covers(self):
        sheet = parse_size("4x5")
        levels = np.full((40, 32), 200, dtype=np.uint8)
        image = ramp_image(levels, sheet.size, get("ferric"))
        box = plate_box(sheet)
        before = np.array(image.crop(box)).copy()
        draw_plate(image, box, ("F 0.0300   k 0.0620", "control"))
        after = np.array(image.crop(box))
        self.assertFalse(np.array_equal(before, after))

    def test_the_plate_does_not_push_any_pixel_over_the_limit(self):
        """The plate is the one place ink is resampled, and BOX is why this holds."""
        sheet = parse_size("4x5")
        rng = np.random.default_rng(6)
        levels = rng.integers(0, LEVELS, (40, 32), dtype=np.uint8)
        image = ramp_image(levels, sheet.size, get("chlorophyll"))
        draw_plate(image, plate_box(sheet), ("F 0.0300   k 0.0620", "chlorophyll"))
        self.assertLessEqual(int(ink_percent(image).max()), MAX_TAC)

    def _weights(self, resample):
        plate, type_mask = plate_masks(420, 90, ("F 0.0300   k 0.0620", "chlorophyll"), resample)
        return min(plate.min(), type_mask.min()), max(plate.max(), type_mask.max())

    def test_box_produces_blend_weights_inside_zero_to_one(self):
        """A box reduction is an average, so a weight cannot leave the range of its inputs."""
        low, high = self._weights(Image.BOX)
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(high, 1.0)

    def test_lanczos_produces_weights_outside_zero_to_one(self):
        """Its negative lobes turn a blend into an extrapolation past both endpoint mixes, and an
        extrapolation past a mix at 258% coverage is how a file that looked safe comes back."""
        low, high = self._weights(Image.LANCZOS)
        self.assertTrue(low < 0.0 or high > 1.0, f"weights stayed inside: {low} to {high}")

    def test_the_default_filter_is_one_that_cannot_overshoot(self):
        """The two tests above pass `resample` explicitly, so neither one pins the default.

        That gap is not hypothetical. The sabotage suite changed the default from BOX to LANCZOS
        and both tests above went on passing, because each was still handing in the filter it
        wanted to talk about. Callers do not: `draw_plate` takes the default. So this calls
        `plate_masks` the way the pipeline calls it, with no filter named at all.
        """
        plate, type_mask = plate_masks(420, 90, ("F 0.0300   k 0.0620", "chlorophyll"))
        low = min(plate.min(), type_mask.min())
        high = max(plate.max(), type_mask.max())
        self.assertGreaterEqual(low, 0.0, f"the default filter undershot to {low}")
        self.assertLessEqual(high, 1.0, f"the default filter overshot to {high}")

    def test_a_paper_plate_over_heavy_ink_lightens_it(self):
        sheet = parse_size("4x5")
        levels = np.full((40, 32), LEVELS - 1, dtype=np.uint8)
        image = ramp_image(levels, sheet.size, get("ferric"))
        box = plate_box(sheet)
        heavy_before = float(ink_percent(image).mean())
        draw_plate(image, box, ("F", "k"), plate_ink=PAPER)
        self.assertLess(float(ink_percent(image).mean()), heavy_before)


class CaptionFit(unittest.TestCase):
    """A caption wider than its plate is not an overflow. The mask clips it, and it looks fine.

    Found by rendering a poster and looking at it: four of the five were setting a second line that
    ran off the plate and lost its tail, on the line that carries NOT SETTLED. Every numeric test
    in this file passed while that was true.
    """

    LONG = "gray-scott chaos / NOT SETTLED, step 200,000 / seed 4 / process"

    def last_ink_column(self, mask: np.ndarray) -> int:
        columns = np.nonzero(mask.sum(axis=0) > 0)[0]
        return int(columns[-1]) if columns.size else -1

    def test_fit_font_returns_the_largest_size_that_fits(self):
        path = find_font()
        font = fit_font(path, self.LONG, 400, 90)
        self.assertLessEqual(font.getbbox(self.LONG)[2], 400)
        one_bigger = ImageFont.truetype(path, font.size + 1)
        self.assertGreater(one_bigger.getbbox(self.LONG)[2], 400)

    def test_a_caption_that_already_fits_is_left_at_the_size_asked_for(self):
        font = fit_font(find_font(), "F 0.0300", 400, 40)
        self.assertEqual(font.size, 40)

    def test_a_caption_that_cannot_be_made_to_fit_is_refused_by_name(self):
        with self.assertRaises(ValueError) as caught:
            fit_font(find_font(), "x" * 400, 40, 60)
        message = str(caught.exception)
        self.assertIn(f"{MIN_TYPE_PX} px type", message)
        self.assertIn("plate allows 40", message)

    def test_a_long_caption_is_set_smaller_rather_than_cut_off(self):
        _, type_mask = plate_masks(300, 60, ("F 0.0183   k 0.0450", self.LONG))
        last = self.last_ink_column(type_mask)
        self.assertGreater(last, 0, "the plate carries no type at all")
        # Clipping shows up as ink running into the last column of the plate. A fitted line stops
        # short of it, inside the same margin it starts from.
        self.assertLess(last, 300 - 4, f"the type reaches column {last} of 300 and is being cut")
        self.assertEqual(float(type_mask[:, -3:].max()), 0.0)

    def test_every_poster_caption_fits_the_plate_it_is_printed_on(self):
        sheet = parse_size(POSTER_SIZE, POSTER_DPI)
        left, top, right, bottom = plate_box(sheet)
        width, height = right - left, bottom - top
        for name, feed, kill, seed, ramp in PLAN:
            entry = {"feed": feed, "kill": kill, "seed": seed, "ramp": ramp,
                     "label": "chaos", "settled": False, "steps": 200_000}
            _, type_mask = plate_masks(width, height, caption(entry))
            last = self.last_ink_column(type_mask)
            self.assertLess(last, width - 4, f"{name}: the caption is cut at column {last}")

    def test_a_plate_too_short_for_two_lines_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            plate_masks(600, 10, ("F 0.0300   k 0.0620", "gray-scott spots / settled"))
        self.assertIn("cut off along the bottom edge", str(caught.exception))


class Compose(unittest.TestCase):
    def test_a_small_poster_comes_out_whole(self):
        sheet = parse_size("4x5")
        rng = np.random.default_rng(7)
        levels = rng.integers(0, LEVELS, (48, 38), dtype=np.uint8)
        image, focal = compose(levels, sheet, "cyanotype", ("F 0.03   k 0.062", "control"))
        self.assertEqual(image.mode, "CMYK")
        self.assertEqual(image.size, sheet.size)
        sl, st, sr, sb = sheet.safe_box
        self.assertTrue(sl <= focal[0] and st <= focal[1] and focal[2] <= sr and focal[3] <= sb)
        self.assertLessEqual(int(ink_percent(image).max()), MAX_TAC)

    def test_the_same_field_composes_to_the_same_pixels(self):
        sheet = parse_size("4x5")
        levels = np.full((48, 38), 128, dtype=np.uint8)
        first, _ = compose(levels, sheet, "ferric", ("a", "b"))
        second, _ = compose(levels, sheet, "ferric", ("a", "b"))
        self.assertTrue(np.array_equal(np.array(first), np.array(second)))

    def test_the_artwork_runs_into_the_bleed(self):
        """An all over pattern fills the canvas, so the bleed ring carries ink by construction."""
        sheet = parse_size("4x5")
        rng = np.random.default_rng(8)
        levels = rng.integers(120, LEVELS, (48, 38), dtype=np.uint8)
        image, _ = compose(levels, sheet, "ferric", ("a", "b"))
        tac = ink_percent(image)
        left, top, right, bottom = sheet.trim_box
        for corner in (tac[:top, :left], tac[:top, right:],
                       tac[bottom:, :left], tac[bottom:, right:]):
            self.assertGreater(float(corner.min()), 0.0)


if __name__ == "__main__":
    unittest.main()
