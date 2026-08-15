"""The sweep, the poster manifest, and the two things about them that can silently go wrong."""

from __future__ import annotations

import os
import unittest

import numpy as np

from rdpress import posters as poster_line
from rdpress import sweep as sweep_mod
from rdpress.classify import LABELS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEEP_PATH = os.path.join(ROOT, "data", "sweep.json")
POSTER_PATH = os.path.join(ROOT, "data", "posters.json")


class Axis(unittest.TestCase):
    def test_an_axis_reaches_both_ends(self):
        axis = sweep_mod._axis(0.0, 1.0, 5)
        self.assertEqual(axis, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_an_axis_is_rounded_so_it_is_the_same_text_everywhere(self):
        for value in sweep_mod._axis(0.005, 0.085, 25):
            self.assertEqual(value, round(value, 6))

    def test_an_axis_of_one_point_is_refused(self):
        with self.assertRaises(ValueError):
            sweep_mod._axis(0.0, 1.0, 1)


class Parallelism(unittest.TestCase):
    def test_the_result_does_not_depend_on_the_worker_count(self):
        """Every cell is seeded independently, so this must hold. Asserted rather than assumed."""
        spec = sweep_mod.SweepSpec(feed_lo=0.03, feed_hi=0.05, kill_lo=0.06, kill_hi=0.062,
                                   n_feed=2, n_kill=2, size=48, steps=2_000, window=500)
        one = sweep_mod.run_sweep(spec, workers=1)
        many = sweep_mod.run_sweep(spec, workers=3)
        self.assertEqual(one["cells"], many["cells"])
        self.assertEqual(one["counts"], many["counts"])

    def test_the_cells_come_back_in_a_fixed_order(self):
        spec = sweep_mod.SweepSpec(n_feed=3, n_kill=2, size=48, steps=1_000, window=250)
        data = sweep_mod.run_sweep(spec, workers=3)
        self.assertEqual([(c["i"], c["j"]) for c in data["cells"]],
                         [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)])


class CommittedMap(unittest.TestCase):
    """The map on disk is the finding, so its shape is checked rather than trusted."""

    def setUp(self):
        if not os.path.exists(SWEEP_PATH):
            self.fail(f"{SWEEP_PATH} is missing. Rebuild it with: python3 -m rdpress sweep")
        self.data = sweep_mod.load(SWEEP_PATH)

    def test_every_cell_carries_a_label_this_project_defines(self):
        for cell in self.data["cells"]:
            self.assertIn(cell["label"], LABELS)

    def test_the_grid_is_complete(self):
        spec = self.data["spec"]
        self.assertEqual(len(self.data["cells"]), spec["n_feed"] * spec["n_kill"])
        seen = {(c["i"], c["j"]) for c in self.data["cells"]}
        self.assertEqual(len(seen), len(self.data["cells"]))

    def test_the_counts_agree_with_the_cells(self):
        counted = {label: 0 for label in LABELS}
        for cell in self.data["cells"]:
            counted[cell["label"]] += 1
        self.assertEqual({k: v for k, v in self.data["counts"].items() if v},
                         {k: v for k, v in counted.items() if v})

    def test_nothing_diverged(self):
        self.assertEqual(self.data["counts"].get("unstable", 0), 0)

    def test_more_than_one_regime_was_found(self):
        """A map that is all one label would mean the classifier or the range is wrong."""
        present = [label for label, count in self.data["counts"].items() if count]
        self.assertGreaterEqual(len(present), 4)

    def test_the_dull_part_of_the_plane_really_is_most_of_it(self):
        total = len(self.data["cells"])
        dull = self.data["counts"].get("dead", 0) + self.data["counts"].get("uniform", 0)
        self.assertGreater(dull, total * 0.3)


class PosterManifest(unittest.TestCase):
    def setUp(self):
        if not os.path.exists(POSTER_PATH):
            self.fail(f"{POSTER_PATH} is missing. Rebuild it with: python3 -m rdpress fields")
        self.data = poster_line.load(POSTER_PATH)

    def test_the_manifest_matches_the_plan(self):
        names = [entry["name"] for entry in self.data["posters"]]
        self.assertEqual(names, [row[0] for row in poster_line.PLAN])

    def test_every_cached_field_decodes_to_its_recorded_digest(self):
        for entry in self.data["posters"]:
            levels = poster_line.decode_field(entry["field"], entry["rows"], entry["cols"])
            self.assertEqual(poster_line.digest(levels.tobytes()), entry["field_sha256"],
                             entry["name"])

    def test_a_field_of_the_wrong_shape_is_refused_by_the_shape_check(self):
        """The message matters here, not the type. numpy's own reshape raises ValueError a line
        later, so asserting only the type passes with the shape check deleted. The sabotage suite
        found that: disabling the check was not caught until this asserted the wording."""
        entry = self.data["posters"][0]
        with self.assertRaises(ValueError) as caught:
            poster_line.decode_field(entry["field"], entry["rows"] + 1, entry["cols"])
        message = str(caught.exception)
        self.assertIn("the cached field is", message)
        self.assertIn(f"{entry['rows'] + 1}x{entry['cols']} needs", message)

    def test_the_cached_fields_are_small_enough_to_commit(self):
        for entry in self.data["posters"]:
            self.assertLess(len(entry["field"]), 60_000, entry["name"])

    def test_a_poster_that_did_not_settle_says_so_on_its_own_caption(self):
        unsettled = [e for e in self.data["posters"] if not e["settled"]]
        self.assertTrue(unsettled, "the line is supposed to include an unsettled regime")
        for entry in unsettled:
            self.assertIn("NOT SETTLED", poster_line.caption(entry)[1])
        for entry in [e for e in self.data["posters"] if e["settled"]]:
            self.assertIn("settled", poster_line.caption(entry)[1])
            self.assertNotIn("NOT SETTLED", poster_line.caption(entry)[1])

    def test_the_line_covers_more_than_one_regime(self):
        self.assertGreaterEqual(len({e["label"] for e in self.data["posters"]}), 3)

    def test_the_encoding_is_a_round_trip(self):
        rng = np.random.default_rng(9)
        levels = rng.integers(0, 256, (37, 29), dtype=np.uint8)
        text = poster_line.encode_field(levels)
        self.assertTrue(np.array_equal(poster_line.decode_field(text, 37, 29), levels))

    def test_the_encoding_carries_no_clock(self):
        """A gzip header would put the current time inside a committed artefact."""
        levels = np.zeros((32, 32), dtype=np.uint8)
        self.assertEqual(poster_line.encode_field(levels), poster_line.encode_field(levels))


if __name__ == "__main__":
    unittest.main()
