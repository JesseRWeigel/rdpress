#!/usr/bin/env python3
"""Break the package on purpose and require the tests to notice.

A test suite that passes proves nothing on its own. It has to be shown failing on a tree that is
actually wrong, or "all green" only means "nothing ran".

Three gates, and a sabotage counts only if it clears all three.

  1. It APPLIES. The edit changed the source. A patch whose target text has drifted silently does
     nothing, and a suite that passes against an unmodified tree looks like a suite that caught
     something.
  2. It MOVES THE MEASUREMENT. `scripts/measure.py` must print a different fingerprint. A change
     that alters no output is a refactor, and requiring the tests to catch it would be requiring
     them to have an opinion about style.
  3. Only then, it is CAUGHT. The unit suite must fail.

Guard code inverts gate 2. Disabling a check that nothing currently trips changes no output at all,
so the requirement becomes the opposite: the fingerprint must stay identical and the suite must
fail anyway. A guard whose removal changes the output was never dormant.

The null control runs first. An unmodified copy of the tree, in a directory with a different name
and a different path length, must fingerprint identically. If it does not, the measurement is
tracking the working directory rather than the code, gate 2 passes for free for every sabotage
below, and the whole run is void.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = {".git", ".venv", "__pycache__", "out", "docs"}

# The unit suite is the thing under test here, so the sabotage runs it directly rather than
# through verify.sh. `data/` is copied because several tests read the committed map.
UNIT = ["-m", "unittest", "discover", "-s", "tests", "-t", "."]

# (name, file, find, replace, dormant)
SABOTAGES = [
    # --- the integrator
    ("the laplacian loses one of its four neighbours", "rdpress/gs.py",
     "        np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4.0 * a",
     "        np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) - 3.0 * a", False),
    ("the initial condition stops depending on the seed", "rdpress/gs.py",
     "    rng = np.random.default_rng(seed)", "    rng = np.random.default_rng(12345)", False),
    # Targets the constant rather than the two `rng.uniform` lines. Those lines were written
    # against the literals `-0.01, 0.01` and the code has since moved the amplitude into NOISE,
    # so the sabotage stopped applying and the suite reported it as a gate 1 failure rather than
    # silently passing. Editing the constant survives that refactor and any like it.
    ("the noise that breaks the symmetry is dropped", "rdpress/gs.py",
     "NOISE = 0.01", "NOISE = 0.0", False),
    ("the residual is not divided by the amplitude", "rdpress/gs.py",
     "        return float(self.residual / amplitude)", "        return float(self.residual)",
     False),
    ("everything is declared settled", "rdpress/gs.py",
     "        return bool(np.isfinite(value) and value < SETTLED_REL_RESIDUAL)",
     "        return True", False),
    ("the flush wipes out live concentrations too", "rdpress/gs.py",
     "FLUSH_BELOW = 1e-30", "FLUSH_BELOW = 1e-2", False),
    ("a grid too small to hold a pattern is accepted", "rdpress/gs.py",
     "    if rows < 32 or cols < 32:", "    if False:", True),
    ("a rate outside the Gray-Scott range is accepted", "rdpress/gs.py",
     "        if not 0.0 <= self.feed <= 0.2:", "        if True is False:", True),

    # --- the classifier
    ("the dead test never fires", "rdpress/classify.py",
     "    if v_max < DEAD_VMAX:", "    if False:", False),
    ("round and elongated are no longer told apart", "rdpress/classify.py",
     "SPOT_CIRCULARITY = 0.45", "SPOT_CIRCULARITY = 0.0", False),
    ("orientation is measured at single angles instead of doubled ones", "rdpress/classify.py",
     "    order = np.abs(np.sum(weights * np.exp(2j * angle))) / weights.sum()",
     "    order = np.abs(np.sum(weights * np.exp(1j * angle))) / weights.sum()", False),
    ("shape is read off the majority phase", "rdpress/classify.py",
     "    return (mask if coverage <= 0.5 else ~mask), coverage",
     "    return mask, coverage", False),
    ("component labelling stops wrapping", "rdpress/classify.py",
     "            right = base + (col + 1) % width", "            right = base + col", False),
    ("perimeter is counted in one direction only", "rdpress/classify.py",
     "    for axis in (0, 1):\n        for shift in (1, -1):",
     "    for axis in (0,):\n        for shift in (1,):", False),
    ("circularity is not weighted by area", "rdpress/classify.py",
     "    weighted = float((circ * areas).sum() / total) if total else 0.0",
     "    weighted = float(circ.mean()) if total else 0.0", False),
    # Dormant, and proven so rather than assumed: no field the sweep produces puts its largest
    # radial power in bin 1, so the published numbers do not move. The guard still has to be
    # caught, and test_the_box_scale_does_not_win_the_peak constructs the field that catches it.
    ("the box scale is left in the radial spectrum", "rdpress/classify.py",
     "    radial[:2] = 0.0", "    radial[:0] = 0.0", True),

    # --- print geometry
    ("bleed rounds down instead of up", "rdpress/spec.py",
     "        return -((-value.numerator) // value.denominator)",
     "        return value.numerator // value.denominator", False),
    ("bleed is left out of the canvas entirely", "rdpress/spec.py",
     "        return (self.px(self.trim_w_in) + 2 * self.bleed_px,\n"
     "                self.px(self.trim_h_in) + 2 * self.bleed_px)",
     "        return self.px(self.trim_w_in), self.px(self.trim_h_in)", False),
    ("the safe area is measured from the canvas instead of the trim", "rdpress/spec.py",
     "        left, top, right, bottom = self.trim_box\n        inset = self.px_margin(SAFE_IN)",
     "        left, top = 0, 0\n        right, bottom = self.size\n"
     "        inset = self.px_margin(SAFE_IN)", False),
    ("a trim that falls between pixels is accepted", "rdpress/spec.py",
     "        if value.denominator != 1:", "        if False:", True),
    ("a sheet with no area is accepted", "rdpress/spec.py",
     "        if self.trim_w_in <= 0 or self.trim_h_in <= 0:", "        if False:", True),

    # --- ink
    ("percentages convert to bytes on a 0 to 100 scale", "rdpress/ink.py",
     "        return tuple(round(v * 255 / 100) for v in self.values)",
     "        return tuple(min(255, round(v)) for v in self.values)", False),
    ("the coverage limit is not applied when a mix is defined", "rdpress/ink.py",
     "        if self.tac > MAX_TAC - ROUNDING_HEADROOM:", "        if False:", True),
    ("the rounding headroom is given away", "rdpress/ink.py",
     "ROUNDING_HEADROOM = 2", "ROUNDING_HEADROOM = 0", True),
    ("a ramp that does not reach both ends is accepted", "rdpress/ink.py",
     "        if positions[0] != 0.0 or positions[-1] != 1.0:", "        if False:", True),
    ("the ramp is sampled from the wrong stop", "rdpress/ink.py",
     "                mixed = tuple(a + (b - a) * t for a, b in zip(low_ink.values, high_ink.values))",
     "                mixed = tuple(a for a in low_ink.values)", False),

    # --- composition and export
    ("the plate is downsampled with a filter that overshoots", "rdpress/art.py",
     "                resample=Image.BOX) -> tuple[np.ndarray, np.ndarray]:",
     "                resample=Image.LANCZOS) -> tuple[np.ndarray, np.ndarray]:", False),
    ("normalisation uses the raw extremes instead of percentiles", "rdpress/art.py",
     "    low = float(np.percentile(field, LOW_PERCENTILE))\n"
     "    high = float(np.percentile(field, HIGH_PERCENTILE))",
     "    low = float(field.min())\n    high = float(field.max())", False),
    ("the caption plate is placed against the trim instead of inside the safe area",
     "rdpress/art.py",
     "    left, top, right, bottom = sheet.safe_box",
     "    left, top, right, bottom = sheet.trim_box", False),
    ("the caption is set at a fixed size and the plate mask cuts the overflow", "rdpress/art.py",
     "    font_a = fit_font(font_path, lines[0], available, size_a)\n"
     "    font_b = fit_font(font_path, lines[1], available, size_b)",
     "    font_a = ImageFont.truetype(font_path, size_a)\n"
     "    font_b = ImageFont.truetype(font_path, size_b)", False),
    ("the fitter accepts the first size it tries", "rdpress/art.py",
     "        if font.getbbox(text)[2] <= max_width:", "        if True:", False),
    ("a caption that cannot fit even at the smallest type is set anyway", "rdpress/art.py",
     "    raise ValueError(\n"
     "        f\"the caption {text!r} is {smallest.getbbox(text)[2]} px wide at {minimum} px type "
     "and the \"", "    return smallest\n    raise ValueError(\n"
     "        f\"the caption {text!r} is {smallest.getbbox(text)[2]} px wide at {minimum} px type "
     "and the \"", True),
    ("two lines taller than the plate are accepted", "rdpress/art.py",
     "    if bottom > height * scale:", "    if False:", True),
    ("a refused resolution is reported as an unreadable size string", "rdpress/spec.py",
     "    return Sheet(width, height, dpi)",
     "    try:\n        return Sheet(width, height, dpi)\n"
     "    except ValueError as exc:\n        raise ValueError(\n"
     "            f\"cannot read {text!r} as a trim size, expected something like 18x24: {exc}\"\n"
     "        ) from exc", True),
    ("the simulation grid ignores the canvas aspect", "rdpress/art.py",
     "        cols = max(32, int(round(long_side * width / height)))",
     "        cols = long_side", False),
    ("the resolution is not written into the file", "rdpress/press.py",
     "    image.save(path, format=\"TIFF\", compression=\"tiff_lzw\",\n"
     "               dpi=(sheet.dpi, sheet.dpi), icc_profile=profile)",
     "    image.save(path, format=\"TIFF\", compression=\"tiff_lzw\")", True),
    ("coverage is summed on the wrong scale", "rdpress/press.py",
     "    return np.array(image).astype(np.int32).sum(axis=2) * 100 // 255",
     "    return np.array(image).astype(np.int32).sum(axis=2)", False),
    ("the coverage check always agrees", "rdpress/press.py", "    if over:", "    if False:", True),
    ("the safe area check always agrees", "rdpress/press.py",
     "    if not (sleft <= fl and stop <= ft and fr <= sright and fb <= sbottom):",
     "    if False:", True),
    ("the bleed comparison always agrees", "rdpress/press.py",
     "    if ring.size and abs(float(ring.mean()) - float(inner_edge.mean())) > 12:",
     "    if False:", True),
    ("the writer accepts a file that is not CMYK", "rdpress/press.py",
     "    if image.mode != \"CMYK\":\n        raise ValueError",
     "    if False:\n        raise ValueError", True),

    # --- the sweep and the manifest
    ("the sweep axis stops short of its upper end", "rdpress/sweep.py",
     "    return [round(lo + (hi - lo) * i / (count - 1), 6) for i in range(count)]",
     "    return [round(lo + (hi - lo) * i / count, 6) for i in range(count)]", True),
    ("the cached poster field is not checked against its shape", "rdpress/posters.py",
     "    if len(raw) != rows * cols:", "    if False:", True),
    # Not a dormant guard. The fingerprint sets the real poster captions on a plate, so removing
    # the NOT SETTLED half of the line changes what gets drawn. It was scored as dormant until the
    # harness caught the output moving, which is the check working.
    ("an unsettled poster no longer says so on its caption", "rdpress/posters.py",
     "    settled = \"settled\" if entry[\"settled\"] else f\"NOT SETTLED, step {entry['steps']:,}\"",
     "    settled = \"settled\"", False),
]


def copy_tree(destination: str) -> None:
    os.makedirs(destination, exist_ok=True)
    for name in os.listdir(ROOT):
        if name in SKIP:
            continue
        source = os.path.join(ROOT, name)
        target = os.path.join(destination, name)
        if os.path.isdir(source):
            shutil.copytree(source, target, ignore=shutil.ignore_patterns(*SKIP))
        else:
            shutil.copy2(source, target)


def run(tree: str, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args], cwd=tree, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": tree, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def fingerprint(tree: str) -> str | None:
    out = run(tree, ["scripts/measure.py"])
    for line in out.stdout.splitlines():
        if line.startswith("FINGERPRINT "):
            return line.split(" ", 1)[1].strip()
    return None


def tests_pass(tree: str) -> bool:
    return run(tree, UNIT).returncode == 0


def main() -> int:
    workspace = tempfile.mkdtemp(prefix="rdpress-sabotage-")

    baseline_tree = os.path.join(workspace, "baseline")
    copy_tree(baseline_tree)
    baseline = fingerprint(baseline_tree)
    if baseline is None:
        print("FAIL the baseline tree produced no fingerprint at all")
        return 1

    control_tree = os.path.join(workspace, "a-directory-with-an-entirely-different-name")
    copy_tree(control_tree)
    control = fingerprint(control_tree)
    if control != baseline:
        print("FAIL null control: an unmodified copy fingerprinted differently.")
        print(f"     baseline {baseline}\n     control  {control}")
        print("     The measurement tracks the working directory, so gate 2 is free for every")
        print("     sabotage below and this run proves nothing. Not scoring it.")
        return 1
    print(f"null control: an unmodified copy fingerprints identically ({baseline[:16]})")

    if not tests_pass(baseline_tree):
        print("FAIL the suite does not pass on an unsabotaged tree, so a failure below would "
              "mean nothing")
        return 1
    print("baseline: the suite passes before anything is broken\n")

    caught = 0
    failures: list[str] = []
    for index, (name, relative, find, replace, dormant) in enumerate(SABOTAGES):
        tree = os.path.join(workspace, f"s{index:02d}")
        copy_tree(tree)
        path = os.path.join(tree, relative)
        with open(path, encoding="utf-8") as handle:
            original = handle.read()
        if find not in original:
            failures.append(f"{name}: DID NOT APPLY, the target text is not in {relative}")
            print(f"  gate 1 FAIL  {name}")
            continue
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(original.replace(find, replace, 1))

        moved = fingerprint(tree)
        if dormant:
            if moved != baseline:
                failures.append(
                    f"{name}: expected dormant guard code, but the output moved. It was doing "
                    f"something visible, so rerun it as a plain attack rather than a guard."
                )
                print(f"  gate 2 FAIL  {name} (dormant guard changed the output)")
                continue
        else:
            if moved is None:
                failures.append(f"{name}: the tree stopped producing a fingerprint at all")
                print(f"  gate 2 FAIL  {name} (no output to compare)")
                continue
            if moved == baseline:
                failures.append(
                    f"{name}: APPLIED but changed nothing measurable. Either it is dormant guard "
                    f"code, or the fingerprint never exercises the line it edited."
                )
                print(f"  gate 2 FAIL  {name} (output unchanged)")
                continue

        if tests_pass(tree):
            failures.append(f"{name}: NOT CAUGHT, the suite passed on a broken tree")
            print(f"  gate 3 FAIL  {name}")
            continue

        caught += 1
        print(f"  caught       {name} ({'dormant guard' if dormant else 'output moved'})")

    print()
    total = len(SABOTAGES)
    dormant_count = sum(1 for row in SABOTAGES if row[4])
    print(f"{caught} of {total} sabotages caught ({dormant_count} of them scored as dormant code)")
    for message in failures:
        print(f"  FAIL {message}")
    if failures:
        print("SABOTAGE SUITE FAILED")
        return 1
    print("SABOTAGE SUITE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
