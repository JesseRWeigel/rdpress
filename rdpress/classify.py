"""Turn a finished simulation into a named regime, by measurement rather than by eye.

Most of the Gray-Scott feed and kill plane is a uniform field or a dead one. Finding the part that
is not means running a great many parameter pairs and looking at each, and looking at each by eye
does not survive contact with several hundred of them. So every label here comes out of numbers
that are written down, and the thresholds are constants in this file rather than judgements made
once and forgotten.

The seven labels and the metric that earns each one:

  dead      the V species died out.  `v_max` below DEAD_VMAX. U relaxes to 1 and the sheet is bare.
  uniform   alive but flat.  `contrast`, the peak to trough spread of V, below UNIFORM_CONTRAST.
  spots     settled, and the shapes are round.  Area weighted `circularity` at or above
            SPOT_CIRCULARITY, where circularity is 4*pi*area/perimeter^2 on the thresholded mask.
  stripes   settled, shapes elongated, and they share a direction.  `anisotropy` at or above
            STRIPE_ANISOTROPY, the orientation order parameter of the Fourier power in the annulus
            around the dominant wavelength.
  maze      settled, shapes elongated, no shared direction.  The same shapes as stripes with
            `anisotropy` below the threshold.
  mitosis   never settles, and the shapes stay round while their number keeps changing.  Spots
            dividing.  `count_drift` above MITOSIS_COUNT_DRIFT with round shapes.
  chaos     never settles, and the summary statistics of the structure keep moving too.
            `stat_drift`, the change in coverage plus the change in component count across the last
            window, above CHAOS_STAT_DRIFT.

Shape is always measured on the MINORITY phase. Past about half coverage the features are the gaps
rather than the blobs, and a hexagonal lattice of round holes read off the majority phase measures
as one enormous ragged component with a circularity near zero, which would file a spot regime under
maze. Reading the minority phase gets the same answer on both sides of half coverage.

An unsettled pattern whose statistics are steady falls through to its morphology and is labelled by
shape, with `settled` reported as false beside it. A train of stripes drifting sideways is a train
of stripes, and calling it chaos because the pixels move would lose the distinction that the word
chaos is carrying.

Two facts about this decision procedure that are worth stating plainly. It is ordered, so the
first clause that matches wins and the order is part of the definition. And it is checked against
controls in `tests/test_classify.py`: a field built to be dead has to come back dead, a lattice of
discs has to come back spots, a sine grating has to come back stripes. Without those the classifier
could be labelling noise consistently and nothing here would notice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .gs import Params, Run

# --- thresholds -------------------------------------------------------------------------------

# Below this peak concentration there is no V left to make a pattern out of.
DEAD_VMAX = 0.05

# Peak to trough spread of V. Below this the field is flat enough that any structure in it is
# under a thousandth of the ink range and would print as a single tone.
UNIFORM_CONTRAST = 0.02

# 4*pi*A/P^2 on a pixel mask. A discretised disc measures about 0.62 with edge counted perimeter
# rather than the 1.0 of the continuous formula, and a worm of width w and length L measures about
# pi*w/L. The threshold sits between the two.
SPOT_CIRCULARITY = 0.45

# Orientation order parameter. A single grating is 1.0, an isotropic labyrinth is near 0, and a
# hexagonal spot lattice is also near 0 because six fold symmetry cancels under doubled angles.
STRIPE_ANISOTROPY = 0.35

# Relative change in the number of components across the last window, as a fraction of the count.
MITOSIS_COUNT_DRIFT = 0.04

# Coverage drift plus count drift across the last window. Above this the structure is not merely
# moving, it is being rebuilt.
CHAOS_STAT_DRIFT = 0.15

LABELS = ("dead", "uniform", "spots", "stripes", "maze", "mitosis", "chaos", "unstable")
INTERESTING = ("spots", "stripes", "maze", "mitosis", "chaos")


@dataclass(frozen=True)
class Metrics:
    label: str
    v_max: float
    v_min: float
    v_mean: float
    contrast: float
    coverage: float
    components: int
    circularity: float
    anisotropy: float
    wavelength: float
    rel_residual: float
    count_drift: float
    stat_drift: float
    settled: bool

    def as_dict(self) -> dict:
        return asdict(self)


def _round(value: float, places: int = 6) -> float:
    """Everything reported gets rounded, so a fingerprint does not track the last bit of a float."""
    if not np.isfinite(value):
        return 0.0
    return float(round(float(value), places))


def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Four connected labelling with periodic wrap, by union find.

    Periodic because the simulation is periodic. Labelling without the wrap would cut every
    feature that crosses an edge in two and inflate the component count, which is exactly the
    number the mitosis test depends on.
    """
    height, width = mask.shape
    parent = list(range(height * width))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    flat = mask.reshape(-1)
    for row in range(height):
        base = row * width
        below = ((row + 1) % height) * width
        for col in range(width):
            here = base + col
            if not flat[here]:
                continue
            right = base + (col + 1) % width
            if flat[right]:
                union(here, right)
            down = below + col
            if flat[down]:
                union(here, down)

    labels = np.zeros(height * width, dtype=np.int32)
    seen: dict[int, int] = {}
    for index in range(height * width):
        if not flat[index]:
            continue
        root = find(index)
        if root not in seen:
            seen[root] = len(seen) + 1
        labels[index] = seen[root]
    return labels.reshape(height, width), len(seen)


def shape_stats(mask: np.ndarray) -> tuple[int, float]:
    """Component count and the area weighted circularity of the mask.

    Perimeter is counted as mask edges that face a non-mask neighbour, with the wrap. Area
    weighting rather than a plain mean, because a field of long worms often carries a scatter of
    single pixel specks and a plain mean would let the specks, each of which is perfectly round,
    outvote the worms.
    """
    labels, count = label_components(mask)
    if count == 0:
        return 0, 0.0

    areas = np.bincount(labels.reshape(-1), minlength=count + 1)[1:]
    perims = np.zeros(count + 1, dtype=np.int64)
    for axis in (0, 1):
        for shift in (1, -1):
            neighbour = np.roll(mask, shift, axis)
            edge = mask & ~neighbour
            perims += np.bincount(labels[edge], minlength=count + 1)

    perims = perims[1:]
    circ = np.zeros(count, dtype=np.float64)
    good = perims > 0
    circ[good] = 4.0 * np.pi * areas[good] / (perims[good].astype(np.float64) ** 2)
    circ = np.clip(circ, 0.0, 1.0)
    total = float(areas.sum())
    weighted = float((circ * areas).sum() / total) if total else 0.0
    return count, weighted


def spectrum_stats(field: np.ndarray) -> tuple[float, float]:
    """Dominant wavelength in pixels and the orientation order parameter around it.

    The order parameter uses doubled angles because a grating and the same grating turned by 180
    degrees are the same grating. That is also what makes a hexagonal spot lattice score near
    zero: its three axes are 120 degrees apart, doubling sends them to 240 degrees apart, and three
    unit vectors at 120 degrees sum to nothing.
    """
    centred = field - field.mean()
    if not np.any(centred):
        return 0.0, 0.0
    power = np.abs(np.fft.fftshift(np.fft.fft2(centred))) ** 2
    height, width = power.shape
    yy, xx = np.mgrid[0:height, 0:width]
    cy, cx = height // 2, width // 2
    dy = yy - cy
    dx = xx - cx
    radius = np.sqrt(dy * dy + dx * dx)

    bins = np.rint(radius).astype(np.int64)
    limit = min(cy, cx)
    radial = np.bincount(bins.reshape(-1), weights=power.reshape(-1),
                         minlength=limit + 1)[: limit + 1]
    radial[:2] = 0.0  # the mean and the box scale carry no pattern information
    if radial.sum() <= 0:
        return 0.0, 0.0
    peak = int(np.argmax(radial))
    if peak == 0:
        return 0.0, 0.0
    wavelength = float(height) / peak

    band = max(1.5, 0.2 * peak)
    ring = (np.abs(radius - peak) <= band) & (radius >= 2)
    weights = power[ring]
    if weights.sum() <= 0:
        return wavelength, 0.0
    angle = np.arctan2(dy[ring], dx[ring])
    order = np.abs(np.sum(weights * np.exp(2j * angle))) / weights.sum()
    return wavelength, float(order)


def feature_mask(field: np.ndarray) -> tuple[np.ndarray, float]:
    """Threshold at the midpoint, then hand back whichever phase is the minority.

    Returns the feature mask and the coverage of the high-V phase, which is reported unflipped so
    the map still says how much of the sheet is dark.
    """
    low, high = float(field.min()), float(field.max())
    mask = field > low + 0.5 * (high - low)
    coverage = float(mask.mean())
    return (mask if coverage <= 0.5 else ~mask), coverage


def classify(run) -> Metrics:
    """Apply the ordered decision procedure to a finished run."""
    v = run.v
    if run.unstable:
        return Metrics("unstable", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False)

    v_max = float(v.max())
    v_min = float(v.min())
    v_mean = float(v.mean())
    contrast = v_max - v_min

    rel_residual = run.rel_residual
    settled = run.settled

    mask, coverage = feature_mask(v)
    components, circularity = shape_stats(mask)
    wavelength, anisotropy = spectrum_stats(v)

    earlier_mask, earlier_coverage = feature_mask(run.v_earlier)
    _, earlier_count = label_components(earlier_mask)
    count_drift = abs(components - earlier_count) / max(components, earlier_count, 1)
    coverage_drift = abs(coverage - earlier_coverage) / max(coverage, 1e-6)
    stat_drift = count_drift + coverage_drift

    if v_max < DEAD_VMAX:
        label = "dead"
    elif contrast < UNIFORM_CONTRAST:
        label = "uniform"
    elif not settled and circularity >= SPOT_CIRCULARITY and count_drift > MITOSIS_COUNT_DRIFT:
        label = "mitosis"
    elif not settled and stat_drift > CHAOS_STAT_DRIFT:
        label = "chaos"
    elif circularity >= SPOT_CIRCULARITY:
        label = "spots"
    elif anisotropy >= STRIPE_ANISOTROPY:
        label = "stripes"
    else:
        label = "maze"

    return Metrics(
        label=label,
        v_max=_round(v_max), v_min=_round(v_min), v_mean=_round(v_mean),
        contrast=_round(contrast), coverage=_round(coverage),
        components=int(components), circularity=_round(circularity),
        anisotropy=_round(anisotropy), wavelength=_round(wavelength, 3),
        rel_residual=_round(rel_residual), count_drift=_round(count_drift),
        stat_drift=_round(stat_drift), settled=settled,
    )


def classify_field(v: np.ndarray, v_earlier: np.ndarray | None = None,
                   residual: float = 0.0) -> Metrics:
    """Classify a field that no simulation produced.

    This exists for the controls. A classifier can be perfectly self consistent and still be
    labelling noise, and the only way to find that out is to hand it fields whose answer is known
    before it runs: a bare field, a flat one, a lattice of discs, a grating. Those live in
    `tests/test_classify.py` and they are the reason any of the labels above can be believed.
    """
    field = np.asarray(v, dtype=np.float64)
    earlier = field if v_earlier is None else np.asarray(v_earlier, dtype=np.float64)
    run = Run(Params(0.0, 0.0), field.shape, 0, 0, field, np.ones_like(field),
              earlier, 1, float(residual), [])
    return classify(run)
