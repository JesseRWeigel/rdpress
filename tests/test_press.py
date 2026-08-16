"""Print geometry, ink, export, and the resampling lesson taken over from pressline."""

from __future__ import annotations

import os
import tempfile
import unittest
from fractions import Fraction

import numpy as np
from PIL import Image

from rdpress.ink import PAPER, RICH_BLACK, ROUNDING_HEADROOM, Ink, Ramp, RAMPS, get
from rdpress.press import check, find_profile, ink_percent, save_print
from rdpress.spec import BLEED_IN, MAX_TAC, SAFE_IN, Sheet, parse_size


class Geometry(unittest.TestCase):
    def test_the_bleed_rounds_up(self):
        """An eighth of an inch at 300 dpi is 37.5 px. Extra bleed is cut off; short bleed is a
        white hairline, which is the defect bleed exists to prevent."""
        self.assertEqual(Sheet(Fraction(18), Fraction(24), 300).bleed_px, 38)
        self.assertEqual(float(BLEED_IN * 300), 37.5)

    def test_the_bleed_rounds_up_at_other_resolutions_too(self):
        self.assertEqual(Sheet(Fraction(18), Fraction(24), 150).bleed_px, 19)
        self.assertEqual(Sheet(Fraction(18), Fraction(24), 400).bleed_px, 50)
        self.assertEqual(Sheet(Fraction(18), Fraction(24), 301).bleed_px, 38)

    def test_the_trim_must_be_exact_pixels(self):
        sheet = Sheet(Fraction("18.001"), Fraction(24), 300)
        with self.assertRaises(ValueError):
            sheet.size

    def test_a_trim_that_is_exact_is_accepted_even_when_it_looks_awkward(self):
        """24.01 inches at 300 dpi is 7203 pixels exactly. Awkward looking is not fractional."""
        sheet = Sheet(Fraction(18), Fraction("24.01"), 300)
        self.assertEqual(sheet.px(Fraction("24.01")), 7203)

    def test_the_canvas_is_the_trim_plus_two_bleeds(self):
        sheet = parse_size("11x14")
        self.assertEqual(sheet.size, (11 * 300 + 76, 14 * 300 + 76))

    def test_the_trim_box_sits_inside_the_canvas_by_the_bleed(self):
        sheet = parse_size("11x14")
        left, top, right, bottom = sheet.trim_box
        self.assertEqual((left, top), (38, 38))
        self.assertEqual((right - left, bottom - top), (3300, 4200))

    def test_the_safe_box_sits_inside_the_trim_by_a_quarter_inch(self):
        sheet = parse_size("11x14")
        inset = sheet.px_margin(SAFE_IN)
        self.assertEqual(inset, 75)
        tl, tt, tr, tb = sheet.trim_box
        sl, st, sr, sb = sheet.safe_box
        self.assertEqual((sl - tl, st - tt, tr - sr, tb - sb), (75, 75, 75, 75))

    def test_a_sheet_with_no_area_is_refused(self):
        with self.assertRaises(ValueError):
            Sheet(Fraction(0), Fraction(24))
        with self.assertRaises(ValueError):
            Sheet(Fraction(18), Fraction(-1))

    def test_a_resolution_no_press_accepts_is_refused(self):
        with self.assertRaises(ValueError):
            Sheet(Fraction(18), Fraction(24), 36)

    def test_a_size_string_that_is_not_a_size_is_refused(self):
        for text in ("eighteen", "18", "18x"):
            with self.assertRaises(ValueError) as caught:
                parse_size(text)
            self.assertIn("as a trim size", str(caught.exception), text)

    def test_a_size_that_reads_fine_and_has_no_area_is_refused_as_such(self):
        """`18x0` is two readable numbers. The complaint is about the paper, not the spelling."""
        with self.assertRaises(ValueError) as caught:
            parse_size("18x0")
        self.assertIn("not a piece of paper", str(caught.exception))

    def test_a_refused_resolution_says_so_rather_than_blaming_the_size(self):
        """The size string is well formed. Reporting it as unreadable sends the reader to the
        wrong argument, which is how a preview at 26 dpi looked like a broken size string."""
        with self.assertRaises(ValueError) as caught:
            parse_size("11x14", 26)
        message = str(caught.exception)
        self.assertIn("26 dpi", message)
        self.assertNotIn("cannot read", message)


class InkMixes(unittest.TestCase):
    def test_a_mix_over_the_limit_is_refused_where_it_is_defined(self):
        with self.assertRaises(ValueError):
            Ink("too heavy", 100, 100, 100, 100)

    def test_the_limit_carries_headroom_for_rounding_to_bytes(self):
        """Four channels each rounding by half a byte is about 0.8% of coverage."""
        self.assertGreater(ROUNDING_HEADROOM, 0.8)
        with self.assertRaises(ValueError):
            Ink("exactly on the limit", 100, 100, 99, 0)  # 299, inside MAX_TAC, past the headroom

    def test_a_channel_outside_zero_to_a_hundred_is_refused(self):
        with self.assertRaises(ValueError):
            Ink("negative", -1, 0, 0, 0)

    def test_percentages_convert_to_bytes_on_the_right_scale(self):
        self.assertEqual(Ink("half", 50, 0, 0, 0).bytes, (128, 0, 0, 0))
        self.assertEqual(RICH_BLACK.bytes, (153, 102, 102, 255))


class Ramps(unittest.TestCase):
    def test_every_shipped_ramp_stays_under_the_limit_as_bytes(self):
        """Checked as written to disk, not as percentages, because the file carries bytes."""
        for name, ramp in RAMPS.items():
            peak = max(sum(entry) * 100 / 255 for entry in ramp.table())
            self.assertLessEqual(peak, MAX_TAC, f"{name} peaks at {peak}%")

    def test_a_ramp_is_linear_between_its_stops(self):
        """The midpoint identity, plus the endpoints it needs in order to mean anything.

        The identity `mid == (low + high) / 2` is satisfied by every constant function, so on its
        own it does not distinguish a linear ramp from a ramp that never moves. The sabotage suite
        proved that rather than argued it: replacing the interpolation with the low stop's values
        made all three samples equal and this test went on passing. So the endpoints are asserted
        to differ first, and the midpoint is asserted to sit strictly between them.
        """
        ramp = get("ferric")
        low = ramp.sample(0.0)
        mid = ramp.sample(0.175)
        high = ramp.sample(0.35)
        self.assertNotEqual(low.values, high.values,
                            "the two stops are equal, so linearity between them says nothing")
        moved = False
        for a, b, c in zip(low.values, mid.values, high.values):
            self.assertAlmostEqual(b, (a + c) / 2, places=6)
            if a != c:
                # Strictly between, on every channel that actually changes across the span.
                self.assertGreater(b, min(a, c))
                self.assertLess(b, max(a, c))
                moved = True
        self.assertTrue(moved, "no channel moved between the stops")

    def test_coverage_between_two_stops_never_exceeds_the_higher_stop(self):
        """The property the whole pipeline rests on. Coverage is linear in the four channels."""
        for ramp in RAMPS.values():
            peak_stop = ramp.peak_tac
            for i in range(0, 1001):
                self.assertLessEqual(ramp.sample(i / 1000).tac, peak_stop + 1e-9)

    def test_a_ramp_that_does_not_reach_both_ends_is_refused(self):
        with self.assertRaises(ValueError):
            Ramp("short", "", ((0.0, PAPER), (0.8, RICH_BLACK)))

    def test_a_ramp_with_stops_out_of_order_is_refused(self):
        with self.assertRaises(ValueError):
            Ramp("jumbled", "", ((0.0, PAPER), (0.9, RICH_BLACK), (0.4, PAPER), (1.0, PAPER)))

    def test_an_unknown_ramp_names_the_ones_that_exist(self):
        with self.assertRaises(ValueError) as caught:
            get("nonesuch")
        self.assertIn("ferric", str(caught.exception))


class Resampling(unittest.TestCase):
    """The lesson pressline learned at the press, reproduced here as a measurement.

    Its README records measuring 241% coverage on a palette whose heaviest colour was 240%, after
    downsampling with Lanczos. The reason is that Lanczos has negative lobes, so it is not an
    average: it can return a value outside the range of its inputs. An average of mixes that each
    obey the limit obeys the limit, which is what makes BOX safe.
    """

    def _bars(self, size: int = 64, block: int = 8):
        """Heavy bars on bare paper. The block width matters and it is the point of this fixture.

        At one pixel bars the pattern sits on the Nyquist limit, Lanczos averages it away and peaks
        at 222%, BELOW the heaviest input, so the overshoot never appears and the test would score
        as a no-op against a filter that is genuinely unsafe. Wide bars give the kernel a hard edge
        to ring against, which is what a real poster has.
        """
        heavy = np.array(Ink("heavy", 60, 60, 60, 60).bytes, dtype=np.float32)
        planes = np.zeros((size, size, 4), dtype=np.float32)
        planes[:] = np.array(PAPER.bytes, dtype=np.float32)
        for column in range(0, size, 2 * block):
            planes[:, column:column + block] = heavy
        return planes

    def _peak_after(self, planes, filt) -> float:
        size = planes.shape[0]
        out = []
        for channel in range(4):
            image = Image.fromarray(planes[:, :, channel], mode="F")
            out.append(np.array(image.resize((size // 2, size // 2), filt)))
        return float(np.sum(out, axis=0).max() * 100 / 255)

    def test_box_downsampling_cannot_exceed_the_heaviest_input(self):
        planes = self._bars()
        heaviest = float(planes.sum(axis=2).max() * 100 / 255)
        self.assertAlmostEqual(self._peak_after(planes, Image.BOX), heaviest, places=3)

    def test_lanczos_downsampling_does_exceed_it(self):
        """Measured rather than quoted. If this ever stops being true, the comment in press.py
        explaining why BOX is used has become false and should be rewritten."""
        planes = self._bars()
        heaviest = float(planes.sum(axis=2).max() * 100 / 255)
        peak = self._peak_after(planes, Image.LANCZOS)
        self.assertGreater(peak, heaviest)
        self.assertGreater(peak, 243.0)

    def test_bars_at_the_nyquist_limit_hide_the_overshoot(self):
        """The fixture is doing work. One pixel bars make the unsafe filter look safe."""
        planes = self._bars(block=1)
        heaviest = float(planes.sum(axis=2).max() * 100 / 255)
        self.assertLess(self._peak_after(planes, Image.LANCZOS), heaviest)


class Export(unittest.TestCase):
    def setUp(self):
        self.sheet = parse_size("2x3")
        self.dir = tempfile.mkdtemp(prefix="rdpress-test-")

    def tearDown(self):
        for name in os.listdir(self.dir):
            os.remove(os.path.join(self.dir, name))
        os.rmdir(self.dir)

    def _flat(self, ink: Ink) -> Image.Image:
        return Image.merge("CMYK", [Image.new("L", self.sheet.size, value) for value in ink.bytes])

    def test_a_file_that_is_not_cmyk_is_refused_by_the_writer(self):
        with self.assertRaises(ValueError):
            save_print(Image.new("RGB", self.sheet.size), self.sheet,
                       os.path.join(self.dir, "x.tif"), find_profile())

    def test_a_written_file_carries_its_resolution_and_profile(self):
        path = os.path.join(self.dir, "flat.tif")
        save_print(self._flat(Ink("mid", 20, 20, 20, 20)), self.sheet, path, find_profile())
        report = check(path, self.sheet, self.sheet.safe_box)
        self.assertEqual(report["mode"], "CMYK")
        self.assertEqual(report["dpi"], [300.0, 300.0])
        self.assertGreater(report["profile_bytes"], 100)

    def test_a_file_over_the_coverage_limit_is_caught(self):
        path = os.path.join(self.dir, "heavy.tif")
        solid = Image.merge("CMYK", [Image.new("L", self.sheet.size, 255) for _ in range(4)])
        save_print(solid, self.sheet, path, find_profile())
        report = check(path, self.sheet, self.sheet.safe_box)
        self.assertEqual(report["max_tac"], 400)
        self.assertTrue(any("more than" in p for p in report["problems"]))

    def test_a_focal_element_outside_the_safe_area_is_caught(self):
        path = os.path.join(self.dir, "flat.tif")
        save_print(self._flat(Ink("mid", 20, 20, 20, 20)), self.sheet, path, find_profile())
        outside = (0, 0, self.sheet.size[0], self.sheet.size[1])
        report = check(path, self.sheet, outside)
        self.assertTrue(any("safe area" in p for p in report["problems"]))

    def test_artwork_that_stops_at_the_trim_is_caught(self):
        """Bare paper in the bleed ring with ink at the trim line is the white hairline defect."""
        path = os.path.join(self.dir, "notrim.tif")
        image = self._flat(PAPER)
        left, top, right, bottom = self.sheet.trim_box
        inked = Image.merge("CMYK", [Image.new("L", (right - left, bottom - top), value)
                                     for value in Ink("mid", 40, 40, 40, 40).bytes])
        image.paste(inked, (left, top))
        save_print(image, self.sheet, path, find_profile())
        report = check(path, self.sheet, self.sheet.safe_box)
        self.assertTrue(any("does not run past the cut" in p for p in report["problems"]))

    def test_ink_percent_reads_the_scale_it_claims(self):
        image = self._flat(Ink("fifth", 20, 20, 20, 20))
        self.assertEqual(int(ink_percent(image).max()), 80)


if __name__ == "__main__":
    unittest.main()
