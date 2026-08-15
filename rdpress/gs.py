"""The Gray-Scott reaction diffusion system, run deterministically.

Two chemicals on a periodic square grid. U is fed in at rate `feed` and V is removed at rate
`feed + kill`, and the reaction U + 2V -> 3V converts one into the other:

    dU/dt = du * laplacian(U) - U*V^2 + feed * (1 - U)
    dV/dt = dv * laplacian(V) + U*V^2 - (feed + kill) * V

Everything about the character of the result sits in those two rates. The diffusion constants and
the time step are held fixed here so that a sweep over `feed` and `kill` is a sweep over the thing
that matters and not over five things at once.

Two properties this module is responsible for:

**Determinism.** The initial condition comes from a seeded `numpy.random.Generator`, the
integration is plain float64 forward Euler in a fixed number of steps, and nothing consults the
clock, the process id or the filesystem. The same seed and the same parameters give the same array
bit for bit, which is what makes a poster reproducible from a line in a manifest.

**Convergence, reported rather than assumed.** The field is compared against itself one window
earlier at every checkpoint, and the run carries the residual and a converged flag out with it. A
poster pulled from a run that had not settled is a different poster every time it is generated,
so the honest thing is to measure whether it settled and say so.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field

import numpy as np

# Held fixed across every sweep in this project. The ratio du/dv = 2 is the usual choice and the
# one every published Gray-Scott regime map assumes, so changing it would make the map here
# incomparable with the literature.
DU = 0.16
DV = 0.08
DT = 1.0

# Concentrations below this are zero. Nothing physical happens down there: the reaction term at
# 1e-30 contributes 1e-60. It is here for speed. A dying V field decays exponentially and reaches
# the subnormal float range within a few thousand steps, and subnormal arithmetic on this machine
# runs about three times slower than normal arithmetic, so the dead corner of the parameter plane
# was costing three times what the interesting corner cost. Flushed on a fixed schedule so the
# result stays a function of the seed and the parameters alone.
FLUSH_BELOW = 1e-30
FLUSH_EVERY = 100

# A run has settled when the root mean square change of V across one checkpoint window, divided by
# the root mean square amplitude of the pattern itself, falls below this. The ratio rather than the
# raw change, because a faint pattern and a strong one moving by the same fraction of themselves
# are equally settled and the raw number would call one of them stable and the other not.
SETTLED_REL_RESIDUAL = 0.01

# Amplitude of the uniform noise laid over the whole initial grid.
NOISE = 0.01


@dataclass(frozen=True)
class Params:
    """The two rates that define a Gray-Scott regime."""

    feed: float
    kill: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.feed <= 0.2:
            raise ValueError(f"feed {self.feed} is outside 0 to 0.2, which is not a Gray-Scott rate")
        if not 0.0 <= self.kill <= 0.2:
            raise ValueError(f"kill {self.kill} is outside 0 to 0.2, which is not a Gray-Scott rate")

    @property
    def label(self) -> str:
        return f"F{self.feed:.4f}_k{self.kill:.4f}"


@dataclass
class Run:
    """One completed simulation and the evidence about whether it settled."""

    params: Params
    size: tuple
    seed: int
    steps: int
    v: np.ndarray
    u: np.ndarray
    v_earlier: np.ndarray
    window: int
    residual: float
    history: list = dataclass_field(default_factory=list)

    @property
    def unstable(self) -> bool:
        return not (np.isfinite(self.v).all() and np.isfinite(self.u).all())

    @property
    def amplitude(self) -> float:
        """RMS of V about its own mean. Zero for a dead or perfectly flat field."""
        return float(np.sqrt(np.mean((self.v - self.v.mean()) ** 2)))

    @property
    def rel_residual(self) -> float:
        """How far the field moved in the last window, as a fraction of the pattern amplitude."""
        if self.unstable:
            return float("inf")
        amplitude = self.amplitude
        if amplitude <= 1e-9:
            return 0.0
        return float(self.residual / amplitude)

    @property
    def settled(self) -> bool:
        """Converged, or honestly reported as not.

        A poster taken from a run that had not settled is a different poster on every regeneration,
        so this flag travels with the run into the manifest and the page rather than being decided
        once and forgotten.
        """
        value = self.rel_residual
        return bool(np.isfinite(value) and value < SETTLED_REL_RESIDUAL)


def laplacian(a: np.ndarray) -> np.ndarray:
    """Five point stencil with periodic wrap.

    Periodic rather than reflecting: a reflecting boundary is a real physical wall and it pins
    stripes perpendicular to itself, which would put an artefact of the box into every pattern and
    then into the regime classification.
    """
    return (
        np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4.0 * a
    )


def as_shape(size) -> tuple[int, int]:
    """`96` means a 96 by 96 grid; `(rows, cols)` means what it says."""
    if isinstance(size, (tuple, list)):
        rows, cols = int(size[0]), int(size[1])
    else:
        rows = cols = int(size)
    if rows < 32 or cols < 32:
        raise ValueError(f"a {rows} by {cols} grid is too small to hold a pattern")
    return rows, cols


def seed_fields(size, seed: int, noise: float = NOISE) -> tuple[np.ndarray, np.ndarray]:
    """U full, V empty, one square of mixed state in the middle, and a little noise everywhere.

    The square is what gets the reaction started. The noise is what makes the seed matter: without
    it every run of the same parameters produces the same fourfold symmetric figure, and a regime
    map built on one symmetric initial condition tells you about that figure rather than about the
    parameter plane.

    `noise=0` exists for one purpose. `scripts/check_independent.py` reintegrates the same system
    in pure Python and compares the numbers, and it can only do that if both sides start from the
    same array. Reproducing numpy's PCG64 and its SeedSequence in pure Python to reach the same
    noise was tried first and is a large amount of code to get wrong; removing the noise from both
    sides makes the comparison exact and needs no reimplementation at all.
    """
    rows, cols = as_shape(size)
    rng = np.random.default_rng(seed)
    u = np.ones((rows, cols), dtype=np.float64)
    v = np.zeros((rows, cols), dtype=np.float64)

    half = max(2, min(rows, cols) // 16)
    row_lo, row_hi = rows // 2 - half, rows // 2 + half
    col_lo, col_hi = cols // 2 - half, cols // 2 + half
    u[row_lo:row_hi, col_lo:col_hi] = 0.50
    v[row_lo:row_hi, col_lo:col_hi] = 0.25

    if noise:
        u += rng.uniform(-noise, noise, (rows, cols))
        v += rng.uniform(-noise, noise, (rows, cols))
    np.clip(u, 0.0, 1.0, out=u)
    np.clip(v, 0.0, 1.0, out=v)
    return u, v


def simulate(
    params: Params,
    size=128,
    steps: int = 6000,
    seed: int = 0,
    window: int = 500,
    noise: float = NOISE,
) -> Run:
    """Integrate forward for a fixed number of steps and report whether it settled.

    A fixed step count rather than a stop-when-converged loop, because several of the interesting
    regimes never converge and a loop would run forever on exactly the parameters worth looking at.
    """
    if steps < window * 2:
        raise ValueError(f"{steps} steps cannot hold two {window} step windows")
    shape = as_shape(size)
    u, v = seed_fields(shape, seed, noise)

    history: list[dict] = []
    v_earlier = v.copy()
    previous = v.copy()
    residual = float("inf")

    for step in range(1, steps + 1):
        uvv = u * v * v
        u += DT * (DU * laplacian(u) - uvv + params.feed * (1.0 - u))
        v += DT * (DV * laplacian(v) + uvv - (params.feed + params.kill) * v)
        if step % FLUSH_EVERY == 0:
            v[np.abs(v) < FLUSH_BELOW] = 0.0
        if step % window == 0 and not (np.isfinite(u).all() and np.isfinite(v).all()):
            return Run(params, shape, seed, step, v, u, previous, window,
                       float("nan"), history)
        if step % window == 0:
            residual = float(np.sqrt(np.mean((v - previous) ** 2)))
            history.append({"step": step, "residual": residual,
                            "v_mean": float(v.mean()), "v_max": float(v.max())})
            if step == steps - window:
                v_earlier = v.copy()
            previous = v.copy()

    if steps % window != 0:
        residual = float(np.sqrt(np.mean((v - previous) ** 2)))

    return Run(params, shape, seed, steps, v, u, v_earlier, window, residual, history)
