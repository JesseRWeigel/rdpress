"""Colour as ink, specified in CMYK from the start, with the coverage limit built into the ramp.

Taken from `pressline`, which found that designing in RGB and converting at the end means picking
colours the press cannot make and discovering it at proof time. Specifying ink mixes directly means
nothing is ever out of gamut, because there is no gamut to be out of.

The addition here is the ramp. A reaction diffusion field is a continuous scalar, so it needs a
continuous colour, and a continuous colour built by interpolating between mixes has a property
worth stating: total area coverage is a linear function of the four channels, so the coverage of a
blend of two mixes is the same blend of their coverages, which cannot exceed the larger of the two.
Check the stops and every value between them is checked. That is why the ramp is defined as stops
rather than as a formula.

The headroom exists because the stops are percentages and the file is bytes. Rounding a percentage
to a byte moves each channel by up to half a byte, so four channels can gain about 0.8 percent of
coverage on the way to disk. A ramp that sits exactly on the limit can land just over it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .spec import MAX_TAC

# Percentage points held back from MAX_TAC so that rounding to bytes cannot cross the limit.
ROUNDING_HEADROOM = 2


@dataclass(frozen=True)
class Ink:
    """One colour as a percentage of each of the four process inks."""

    name: str
    c: float
    m: float
    y: float
    k: float

    def __post_init__(self) -> None:
        for channel, value in zip("cmyk", self.values):
            if not 0 <= value <= 100:
                raise ValueError(f"{self.name}: {channel} is {value}%, outside 0 to 100")
        if self.tac > MAX_TAC - ROUNDING_HEADROOM:
            raise ValueError(
                f"{self.name}: {self.tac}% total ink, above the {MAX_TAC - ROUNDING_HEADROOM}% "
                f"this project allows. The sheet cannot dry and it offsets onto the next one"
            )

    @property
    def values(self) -> tuple[float, float, float, float]:
        return self.c, self.m, self.y, self.k

    @property
    def tac(self) -> float:
        return sum(self.values)

    @property
    def bytes(self) -> tuple[int, int, int, int]:
        """Pillow stores CMYK as 0 to 255 per channel, not as a percentage."""
        return tuple(round(v * 255 / 100) for v in self.values)


PAPER = Ink("paper", 0, 0, 0, 0)

# Solid K alone prints as a washed grey over a large area because the paper shows through, so a
# printer asks for support inks underneath. Kept well below the coverage limit.
RICH_BLACK = Ink("rich black", 60, 40, 40, 100)


@dataclass(frozen=True)
class Ramp:
    """A named sequence of stops from the low end of the field to the high end.

    `stops` is ordered by position, positions run 0 to 1, and the first and last must be at the
    ends so that no value of the field falls outside the ramp.
    """

    name: str
    note: str
    stops: tuple[tuple[float, Ink], ...]

    def __post_init__(self) -> None:
        positions = [p for p, _ in self.stops]
        if len(self.stops) < 2:
            raise ValueError(f"{self.name}: a ramp needs at least two stops")
        if positions != sorted(positions):
            raise ValueError(f"{self.name}: stops are out of order: {positions}")
        if positions[0] != 0.0 or positions[-1] != 1.0:
            raise ValueError(
                f"{self.name}: stops run {positions[0]} to {positions[-1]}, and a field value "
                f"outside that has no colour"
            )

    @property
    def peak_tac(self) -> float:
        """The heaviest coverage anywhere on the ramp, which by linearity is at a stop."""
        return max(ink.tac for _, ink in self.stops)

    def table(self, levels: int = 256) -> list[tuple[int, int, int, int]]:
        """The ramp resolved to a lookup table of byte quadruples.

        A table rather than per pixel interpolation, because a print canvas is tens of millions of
        pixels and a 256 entry table applied by indexing is both faster and exactly reproducible.
        """
        if levels < 2:
            raise ValueError(f"{self.name}: {levels} levels is not a ramp")
        out: list[tuple[int, int, int, int]] = []
        for index in range(levels):
            position = index / (levels - 1)
            out.append(self.sample(position).bytes)
        return out

    def sample(self, position: float) -> Ink:
        """The mix at a position, linearly interpolated between the two stops that bracket it."""
        position = min(1.0, max(0.0, float(position)))
        for i in range(len(self.stops) - 1):
            low_pos, low_ink = self.stops[i]
            high_pos, high_ink = self.stops[i + 1]
            if low_pos <= position <= high_pos:
                span = high_pos - low_pos
                t = 0.0 if span == 0 else (position - low_pos) / span
                mixed = tuple(a + (b - a) * t for a, b in zip(low_ink.values, high_ink.values))
                return Ink(f"{self.name}@{position:.3f}", *mixed)
        return self.stops[-1][1]


RAMPS: dict[str, Ramp] = {
    "ferric": Ramp(
        "ferric", "warm iron oxide over bare stock, the default read",
        (
            (0.00, PAPER),
            (0.35, Ink("bone", 2, 6, 14, 0)),
            (0.62, Ink("rust", 8, 62, 78, 4)),
            (0.85, Ink("oxblood", 26, 88, 74, 22)),
            (1.00, RICH_BLACK),
        ),
    ),
    "cyanotype": Ramp(
        "cyanotype", "a blueprint, where the ink is one hue and only the load changes",
        (
            (0.00, PAPER),
            (0.30, Ink("wash", 24, 8, 2, 0)),
            (0.66, Ink("prussian", 78, 42, 10, 4)),
            (1.00, Ink("indigo", 92, 66, 30, 32)),
        ),
    ),
    "chlorophyll": Ramp(
        "chlorophyll", "vegetal, and the only ramp here that passes through yellow",
        (
            (0.00, PAPER),
            (0.28, Ink("citron", 6, 2, 46, 0)),
            (0.58, Ink("moss", 48, 16, 82, 2)),
            (0.82, Ink("pine", 82, 40, 76, 18)),
            (1.00, Ink("bark", 62, 52, 60, 84)),
        ),
    ),
    "process": Ramp(
        "process", "the four process inks in order, for reading the separations",
        (
            (0.00, PAPER),
            (0.25, Ink("yellow", 0, 0, 100, 0)),
            (0.50, Ink("magenta", 0, 100, 0, 0)),
            (0.75, Ink("cyan", 100, 0, 0, 0)),
            (1.00, RICH_BLACK),
        ),
    ),
}


def get(name: str) -> Ramp:
    if name not in RAMPS:
        raise ValueError(f"unknown ramp {name!r}. Known: {', '.join(sorted(RAMPS))}")
    return RAMPS[name]
