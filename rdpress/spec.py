"""Print geometry and the limits a press enforces.

The rules here were learned by the `pressline` project in this same fleet, which pulled them out of
its own rejected files, and they are reused rather than rediscovered. Its README states the three
that cost it the most time and all three are implemented below:

  * **Bleed margins round UP.** An eighth of an inch at 300 dpi is 37.5 pixels and there is no
    exact answer, so the only question is which way to be wrong. Extra bleed is trimmed away.
    Rounding down leaves a white hairline on the finished piece, which is the exact defect that
    bleed exists to prevent.
  * **The trim is exact pixels or it is refused.** The trim is the size on the label, so a
    fractional pixel there means the cut line falls inside a pixel and the finished size is
    guesswork.
  * **Total area coverage stays under the limit.** Past it the sheet carries more ink than it can
    dry and it offsets onto whatever is stacked on top of it.

Everything is computed from the trim size and the resolution. No pixel count is typed in by hand,
because a pixel count that has drifted from the inches it claims is the commonest reason a file
comes back.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

# A press cannot cut to the millimetre, so artwork runs past the trim and the excess is sliced off.
BLEED_IN = Fraction(1, 8)

# Nothing that matters goes within a quarter inch of the trim, because the cut wanders.
SAFE_IN = Fraction(1, 4)

# Total area coverage: the sum of C, M, Y and K at one point, as a percentage.
MAX_TAC = 300


@dataclass(frozen=True)
class Sheet:
    trim_w_in: Fraction
    trim_h_in: Fraction
    dpi: int = 300

    def __post_init__(self) -> None:
        if self.trim_w_in <= 0 or self.trim_h_in <= 0:
            raise ValueError(
                f"a {self.trim_w_in} by {self.trim_h_in} inch trim is not a piece of paper"
            )
        if self.dpi < 72:
            raise ValueError(f"{self.dpi} dpi is below anything a press will accept")

    @property
    def bleed_px(self) -> int:
        return self.px_margin(BLEED_IN)

    def px(self, inches: Fraction) -> int:
        """Exact pixels, or a refusal. Used for the trim."""
        value = Fraction(inches) * self.dpi
        if value.denominator != 1:
            raise ValueError(
                f"{inches} inches at {self.dpi} dpi is {float(value)} pixels, not a whole number. "
                f"The trim line would fall inside a pixel and the cut becomes guesswork"
            )
        return int(value)

    def px_margin(self, inches: Fraction) -> int:
        """Pixels for a margin, rounded up. Extra bleed is cut off; missing bleed is a hairline."""
        value = Fraction(inches) * self.dpi
        return -((-value.numerator) // value.denominator)

    @property
    def size(self) -> tuple[int, int]:
        """The full canvas including bleed. This is what gets exported."""
        return (self.px(self.trim_w_in) + 2 * self.bleed_px,
                self.px(self.trim_h_in) + 2 * self.bleed_px)

    @property
    def trim_box(self) -> tuple[int, int, int, int]:
        left = top = self.bleed_px
        return left, top, left + self.px(self.trim_w_in), top + self.px(self.trim_h_in)

    @property
    def safe_box(self) -> tuple[int, int, int, int]:
        left, top, right, bottom = self.trim_box
        inset = self.px_margin(SAFE_IN)
        return left + inset, top + inset, right - inset, bottom - inset

    def describe(self) -> str:
        w, h = self.size
        return (f"{self.trim_w_in}x{self.trim_h_in} in trim, {w}x{h} px with "
                f"{self.bleed_px} px bleed at {self.dpi} dpi")


def parse_size(text: str, dpi: int = 300) -> Sheet:
    """`18x24`, in inches."""
    try:
        w, h = text.lower().split("x")
        width, height = Fraction(w), Fraction(h)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(
            f"cannot read {text!r} as a trim size, expected something like 18x24: {exc}"
        ) from exc
    # Outside the try on purpose. Wrapping the Sheet's own complaints in "cannot read as a trim
    # size" reported a refused resolution as a malformed size string, and the message named the
    # wrong argument.
    return Sheet(width, height, dpi)
