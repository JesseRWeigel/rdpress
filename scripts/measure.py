#!/usr/bin/env python3
"""A deterministic fingerprint of what this package produces. Measurements, never verdicts.

Nothing printed here depends on where the tree lives, what time it is, or how many workers ran.
That is the requirement, and it is the one the fleet has broken before: a harness that
fingerprinted a line containing an absolute temporary path got a different fingerprint on every
run, so every sabotage cleared gate 2 for free and eleven of them proved nothing.
`scripts/sabotage.py` runs a null control against exactly that failure before it scores anything.
"""

from __future__ import annotations

import hashlib
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rdpress.art import (LEVELS, compose, grid_for, plate_box, plate_masks,  # noqa: E402
                         quantise)
from rdpress.classify import classify, classify_field, label_components, spectrum_stats  # noqa: E402
from rdpress.gs import Params, simulate  # noqa: E402
from rdpress.ink import RAMPS  # noqa: E402
from rdpress.posters import PLAN, caption  # noqa: E402
from rdpress.press import ink_percent  # noqa: E402
from rdpress.spec import parse_size  # noqa: E402

SIZES = ("4x5", "11x14", "18x24")
PAIRS = ((0.030, 0.062), (0.026, 0.051), (0.055, 0.062), (0.010, 0.070), (0.014, 0.054))


def control_fields() -> dict:
    """The same shapes the classifier controls use, built here so the fingerprint covers them."""
    size = 64
    yy, xx = np.mgrid[0:size, 0:size]
    fields = {
        "bare": np.zeros((size, size)),
        "flat": np.full((size, size), 0.31),
        "grating": 0.2 + 0.18 * np.sin(2 * np.pi * yy / 12),
    }
    discs = np.zeros((size, size))
    for cy in range(6, size, 12):
        for cx in range(6, size, 12):
            discs = np.maximum(discs, 0.4 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2)) / 23.12))
    fields["discs"] = discs
    fields["holes"] = 0.4 - discs
    return fields


def main() -> int:
    lines = ["=== sheets"]
    for size in SIZES:
        for dpi in (300, 600):
            sheet = parse_size(size, dpi)
            lines.append(f"  {size}@{dpi} canvas={sheet.size} bleed={sheet.bleed_px} "
                         f"trim={sheet.trim_box} safe={sheet.safe_box} "
                         f"grid={grid_for(sheet, 144)}")

    lines.append("=== ramps")
    for name in sorted(RAMPS):
        ramp = RAMPS[name]
        table = ramp.table(LEVELS)
        digest = hashlib.sha256(bytes(v for entry in table for v in entry)).hexdigest()[:16]
        peak = max(sum(entry) * 100 / 255 for entry in table)
        lines.append(f"  {name} stops={len(ramp.stops)} peak_stop={ramp.peak_tac:.1f} "
                     f"peak_bytes={peak:.4f} table={digest}")
        for position in (0.0, 0.25, 0.5, 0.75, 1.0):
            lines.append(f"    @{position:.2f} {ramp.sample(position).bytes}")

    lines.append("=== classifier controls")
    for name, field in sorted(control_fields().items()):
        metrics = classify_field(field)
        lines.append(f"  {name} label={metrics.label} circ={metrics.circularity} "
                     f"aniso={metrics.anisotropy} n={metrics.components} "
                     f"cov={metrics.coverage} wl={metrics.wavelength}")
    seam = np.zeros((32, 32), dtype=bool)
    seam[15:18, 30:] = True
    seam[15:18, :2] = True
    lines.append(f"  seam components={label_components(seam)[1]}")
    lines.append(f"  grating spectrum={spectrum_stats(control_fields()['grating'])}")

    lines.append("=== simulations")
    for feed, kill in PAIRS:
        run = simulate(Params(feed, kill), size=48, steps=6_000, seed=2, window=1_000)
        metrics = classify(run)
        lines.append(
            f"  F{feed:.4f} k{kill:.4f} label={metrics.label} settled={metrics.settled} "
            f"rel={metrics.rel_residual} vmax={metrics.v_max} vmean={metrics.v_mean} "
            f"n={metrics.components} circ={metrics.circularity} aniso={metrics.anisotropy} "
            f"drift={metrics.stat_drift} "
            f"sha={hashlib.sha256(run.v.tobytes()).hexdigest()[:16]}"
        )

    lines.append("=== seeds differ, parameters differ")
    for seed in (0, 1):
        run = simulate(Params(0.030, 0.062), size=48, steps=3_000, seed=seed, window=1_000)
        lines.append(f"  seed={seed} sha={hashlib.sha256(run.v.tobytes()).hexdigest()[:16]} "
                     f"vmax={run.v.max():.9f}")

    lines.append("=== quantised fields")
    for feed, kill in PAIRS[:3]:
        run = simulate(Params(feed, kill), size=48, steps=4_000, seed=1, window=1_000)
        levels = quantise(run.v)
        lines.append(f"  F{feed:.4f} k{kill:.4f} min={levels.min()} max={levels.max()} "
                     f"mean={levels.mean():.6f} "
                     f"sha={hashlib.sha256(levels.tobytes()).hexdigest()[:16]}")

    lines.append("=== caption plates")
    # The real poster captions, on the plate of a small sheet. Every one of them is wider than the
    # plate at the size the plate would like to set, so this section measures the fitting rather
    # than only the drawing, and a fitting that goes back to cutting the line off shows here.
    plate_sheet = parse_size("4x5")
    left, top, right, bottom = plate_box(plate_sheet)
    plate_w, plate_h = right - left, bottom - top
    for name, feed, kill, seed, ramp in PLAN:
        entry = {"feed": feed, "kill": kill, "seed": seed, "ramp": ramp,
                 "label": "chaos", "settled": False, "steps": 200_000}
        _, type_mask = plate_masks(plate_w, plate_h, caption(entry))
        columns = np.nonzero(type_mask.sum(axis=0) > 0)[0]
        pixels = np.rint(np.clip(type_mask, 0.0, 1.0) * 255).astype(np.uint8)
        lines.append(f"  {name} plate={plate_w}x{plate_h} ink={type_mask.sum():.4f} "
                     f"last_col={int(columns[-1]) if columns.size else -1} "
                     f"sha={hashlib.sha256(pixels.tobytes()).hexdigest()[:16]}")

    lines.append("=== composed posters")
    sheet = parse_size("4x5")
    rows, cols = grid_for(sheet, 40)
    run = simulate(Params(0.030, 0.062), size=(rows, cols), steps=6_000, seed=3, window=1_000)
    levels = quantise(run.v)
    for name in sorted(RAMPS):
        image, focal = compose(levels, sheet, name, ("F 0.0300   k 0.0620", f"control / {name}"))
        tac = ink_percent(image)
        lines.append(
            f"  {name} size={image.size} focal={focal} peak={int(tac.max())} "
            f"mean={int(tac.mean())} over300={int(np.count_nonzero(tac > 300))} "
            f"sha={hashlib.sha256(np.array(image).tobytes()).hexdigest()[:16]}"
        )

    print("\n".join(lines))
    print(f"\nFINGERPRINT {hashlib.sha256(chr(10).join(lines).encode()).hexdigest()}")
    print(f"LINES {len(lines)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
