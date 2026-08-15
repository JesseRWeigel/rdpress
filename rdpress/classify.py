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
  chaos     never settles, and the structure itself keeps changing.

Two facts about this decision procedure that are worth stating plainly. It is ordered, so the
first clause that matches wins and the order is part of the definition. And it is checked against
controls in `tests/test_classify.py`: a field built to be dead has to come back dead, a lattice of
discs has to come back spots, a sine grating has to come back stripes. Without those the classifier
could be labelling noise consistently and nothing here would notice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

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

# RMS change of V across one window divided by the RMS amplitude of the pattern. A settled pattern
# decays geometrically through this; the regimes that never settle sit on a plateau above it.
SETTLED_REL_RESIDUAL = 0.01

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


def classify(run) -> Metrics:
    """Apply the ordered decision procedure to a finished run."""
    v = run.v
    if run.unstable:
        return Metrics("unstable", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False)

    v_max = float(v.max())
    v_min = float(v.min())
    v_mean = float(v.mean())
    contrast = v_max - v_min

    amplitude = float(np.sqrt(np.mean((v - v_mean) ** 2)))
    rel_residual = float(run.residual / amplitude) if amplitude > 1e-9 else 0.0
    settled = bool(np.isfinite(rel_residual) and rel_residual < SETTLED_REL_RESIDUAL)

    threshold = v_min + 0.5 * contrast
    mask = v > threshold
    coverage = float(mask.mean())
    components, circularity = shape_stats(mask)
    wavelength, anisotropy = spectrum_stats(v)

    earlier = run.v_earlier
    earlier_low, earlier_high = float(earlier.min()), float(earlier.max())
    earlier_mask = earlier > earlier_low + 0.5 * (earlier_high - earlier_low)
    _, earlier_count = label_components(earlier_mask)
    denominator = max(components, earlier_count, 1)
    count_drift = abs(components - earlier_count) / denominator

    if v_max < DEAD_VMAX:
        label = "dead"
    elif contrast < UNIFORM_CONTRAST:
        label = "uniform"
    elif not settled:
        if circularity >= SPOT_CIRCULARITY and count_drift > MITOSIS_COUNT_DRIFT:
            label = "mitosis"
        else:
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
        settled=settled,
    )
