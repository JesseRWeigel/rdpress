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

# Converged when the root mean square change of V across one checkpoint window falls below this.
# Calibrated in `docs/` from the sweep itself: stable spot and stripe regimes land three or more
# orders of magnitude below it, and the regimes that genuinely never settle stay above it.
CONVERGED_RMS = 1e-6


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
    size: int
    seed: int
    steps: int
    v: np.ndarray
    u: np.ndarray
    v_earlier: np.ndarray
    window: int
    residual: float
    converged: bool
    history: list = dataclass_field(default_factory=list)

    @property
    def unstable(self) -> bool:
        return not (np.isfinite(self.v).all() and np.isfinite(self.u).all())


def laplacian(a: np.ndarray) -> np.ndarray:
    """Five point stencil with periodic wrap.

    Periodic rather than reflecting: a reflecting boundary is a real physical wall and it pins
    stripes perpendicular to itself, which would put an artefact of the box into every pattern and
    then into the regime classification.
    """
    return (
        np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4.0 * a
    )


def seed_fields(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """U full, V empty, one square of mixed state in the middle, and a little noise everywhere.

    The square is what gets the reaction started. The noise is what makes the seed matter: without
    it every run of the same parameters produces the same fourfold symmetric figure, and a regime
    map built on one symmetric initial condition tells you about that figure rather than about the
    parameter plane.
    """
    if size < 32:
        raise ValueError(f"a {size} by {size} grid is too small to hold a pattern")
    rng = np.random.default_rng(seed)
    u = np.ones((size, size), dtype=np.float64)
    v = np.zeros((size, size), dtype=np.float64)

    half = max(2, size // 16)
    centre = size // 2
    lo, hi = centre - half, centre + half
    u[lo:hi, lo:hi] = 0.50
    v[lo:hi, lo:hi] = 0.25

    u += rng.uniform(-0.01, 0.01, (size, size))
    v += rng.uniform(-0.01, 0.01, (size, size))
    np.clip(u, 0.0, 1.0, out=u)
    np.clip(v, 0.0, 1.0, out=v)
    return u, v


def simulate(
    params: Params,
    size: int = 128,
    steps: int = 6000,
    seed: int = 0,
    window: int = 500,
) -> Run:
    """Integrate forward for a fixed number of steps and report whether it settled.

    A fixed step count rather than a stop-when-converged loop, because several of the interesting
    regimes never converge and a loop would run forever on exactly the parameters worth looking at.
    """
    if steps < window * 2:
        raise ValueError(f"{steps} steps cannot hold two {window} step windows")
    u, v = seed_fields(size, seed)

    history: list[dict] = []
    v_earlier = v.copy()
    previous = v.copy()
    residual = float("inf")

    for step in range(1, steps + 1):
        uvv = u * v * v
        u += DT * (DU * laplacian(u) - uvv + params.feed * (1.0 - u))
        v += DT * (DV * laplacian(v) + uvv - (params.feed + params.kill) * v)
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            return Run(params, size, seed, step, v, u, previous, window,
                       float("nan"), False, history)
        if step % window == 0:
            residual = float(np.sqrt(np.mean((v - previous) ** 2)))
            history.append({"step": step, "residual": residual,
                            "v_mean": float(v.mean()), "v_max": float(v.max())})
            if step == steps - window:
                v_earlier = v.copy()
            previous = v.copy()

    if steps % window != 0:
        residual = float(np.sqrt(np.mean((v - previous) ** 2)))

    return Run(params, size, seed, steps, v, u, v_earlier, window,
               residual, bool(residual < CONVERGED_RMS), history)
