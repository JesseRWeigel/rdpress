"""Sweep the feed and kill plane, classify every cell, and write the map out as data.

This is the actual work of the project. The posters are downstream of it. Most of the plane is a
dead field or a uniform one, and the only way to know where the rest of it is, rather than to
repeat where somebody else said it was, is to run every cell and measure each one.

The sweep is embarrassingly parallel and every cell is seeded independently, so the result does not
depend on how many workers ran it. That is asserted in the tests rather than assumed.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from .classify import LABELS, classify
from .gs import DT, DU, DV, Params, simulate

DEFAULT_SIZE = 96
DEFAULT_STEPS = 100_000
DEFAULT_WINDOW = 2_000

# The window the classic Gray-Scott maps are drawn on, widened a little at both ends so that the
# boundary between pattern and death is inside the picture rather than on its edge.
FEED_RANGE = (0.005, 0.085)
KILL_RANGE = (0.030, 0.075)
DEFAULT_STEPS_PER_AXIS = 25


@dataclass(frozen=True)
class SweepSpec:
    feed_lo: float = FEED_RANGE[0]
    feed_hi: float = FEED_RANGE[1]
    kill_lo: float = KILL_RANGE[0]
    kill_hi: float = KILL_RANGE[1]
    n_feed: int = DEFAULT_STEPS_PER_AXIS
    n_kill: int = DEFAULT_STEPS_PER_AXIS
    size: int = DEFAULT_SIZE
    steps: int = DEFAULT_STEPS
    window: int = DEFAULT_WINDOW
    seed: int = 0

    def feeds(self) -> list[float]:
        return _axis(self.feed_lo, self.feed_hi, self.n_feed)

    def kills(self) -> list[float]:
        return _axis(self.kill_lo, self.kill_hi, self.n_kill)

    def cells(self) -> list[tuple[int, int, float, float]]:
        out = []
        for i, feed in enumerate(self.feeds()):
            for j, kill in enumerate(self.kills()):
                out.append((i, j, feed, kill))
        return out

    def as_dict(self) -> dict:
        return {
            "feed_lo": self.feed_lo, "feed_hi": self.feed_hi,
            "kill_lo": self.kill_lo, "kill_hi": self.kill_hi,
            "n_feed": self.n_feed, "n_kill": self.n_kill,
            "size": self.size, "steps": self.steps, "window": self.window, "seed": self.seed,
            "du": DU, "dv": DV, "dt": DT,
        }


def _axis(lo: float, hi: float, count: int) -> list[float]:
    """Rounded to six places so the axis values are the same text in every file that names them."""
    if count < 2:
        raise ValueError(f"an axis needs at least two points, not {count}")
    return [round(lo + (hi - lo) * i / (count - 1), 6) for i in range(count)]


def run_cell(job: tuple) -> dict:
    """One parameter pair, simulated and classified. The unit of work for the pool."""
    i, j, feed, kill, size, steps, window, seed = job
    run = simulate(Params(feed, kill), size=size, steps=steps, seed=seed, window=window)
    metrics = classify(run)
    record = {"i": i, "j": j, "feed": feed, "kill": kill}
    record.update(metrics.as_dict())
    return record


def run_sweep(spec: SweepSpec, workers: int | None = None, progress=None) -> dict:
    jobs = [(i, j, feed, kill, spec.size, spec.steps, spec.window, spec.seed)
            for i, j, feed, kill in spec.cells()]
    results: list[dict] = []
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        for job in jobs:
            results.append(run_cell(job))
            if progress:
                progress(len(results), len(jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for record in pool.map(run_cell, jobs, chunksize=1):
                results.append(record)
                if progress:
                    progress(len(results), len(jobs))

    results.sort(key=lambda r: (r["i"], r["j"]))
    counts = {label: 0 for label in LABELS}
    for record in results:
        counts[record["label"]] = counts.get(record["label"], 0) + 1
    return {"spec": spec.as_dict(), "counts": counts, "cells": results}


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def save(data: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, sort_keys=True)
        handle.write("\n")


def cell_at(data: dict, feed: float, kill: float) -> dict | None:
    for record in data["cells"]:
        if abs(record["feed"] - feed) < 1e-9 and abs(record["kill"] - kill) < 1e-9:
            return record
    return None
