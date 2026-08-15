"""Turn one settled field into one print file.

The order of operations is the whole design, and it is chosen so that the coverage limit is
guaranteed by construction rather than measured and hoped for:

  1. Simulate on a grid whose aspect matches the canvas, so nothing is stretched later.
  2. Normalise the field to 0..1 against its own 2nd and 98th percentiles, then quantise to 256
     levels. This is the artefact that gets cached, and it is small.
  3. Resample the SCALAR field up to the print canvas. Any filter is safe here, because a scalar
     is not ink yet.
  4. Map through the ramp with a 256 entry lookup table. Every entry obeys the coverage limit, so
     every pixel does.
  5. Composite the caption plate. This is the one place ink is resampled, and it uses BOX.

The caption plate is the poster's focal element and it sits inside the safe area, which is what
the safe area is for. It carries the two rates, because on a poster of a Gray-Scott regime the
two rates are the title of the piece.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .gs import Params, Run, simulate
from .ink import Ink, PAPER, RICH_BLACK, Ramp, get as get_ramp
from .spec import Sheet

# Percentiles used to normalise. Not the raw min and max: a single outlying cell would set the
# whole scale and flatten everything else into the bottom of the ramp.
LOW_PERCENTILE = 2.0
HIGH_PERCENTILE = 98.0

LEVELS = 256

# The caption plate is supersampled by this factor and downsampled with BOX. Type has hard edges
# and hard edges alias, and the plate is the only place in this pipeline where ink itself is
# resampled.
PLATE_SUPERSAMPLE = 2

# The smallest type the plate will set, in supersampled pixels. Below this the caption is present
# in the file and unreadable on the sheet, which is the same as not being there.
MIN_TYPE_PX = 7

FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
)


def find_font() -> str:
    for path in FONT_PATHS:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "no monospaced TrueType font found for the caption plate. Install fonts-dejavu-core "
        "(apt install fonts-dejavu-core). Checked: " + ", ".join(FONT_PATHS)
    )


def fit_font(path: str, text: str, max_width: int, size: int,
             minimum: int = MIN_TYPE_PX) -> ImageFont.FreeTypeFont:
    """The largest type at or below `size` whose `text` fits `max_width`, or a refusal.

    The plate composites its type through a mask that is clipped to the plate, so a caption wider
    than the plate is not an error and not an overflow. It is silently cut off mid-word, and the
    line that gets cut is the one carrying NOT SETTLED. Four of the five posters in this repository
    were shipping a truncated second line before this existed, which every numeric test passed
    over and one look at the rendered sheet showed immediately.
    """
    while size >= minimum:
        font = ImageFont.truetype(path, size)
        if font.getbbox(text)[2] <= max_width:
            return font
        size -= 1
    smallest = ImageFont.truetype(path, minimum)
    raise ValueError(
        f"the caption {text!r} is {smallest.getbbox(text)[2]} px wide at {minimum} px type and the "
        f"plate allows {max_width}. Shorten the caption or widen the plate; setting it smaller "
        f"would put type on the sheet nobody can read"
    )


def grid_for(sheet: Sheet, long_side: int) -> tuple[int, int]:
    """A simulation grid with the canvas aspect, longest side `long_side`. Returns (rows, cols)."""
    width, height = sheet.size
    if height >= width:
        rows = long_side
        cols = max(32, int(round(long_side * width / height)))
    else:
        cols = long_side
        rows = max(32, int(round(long_side * height / width)))
    return rows, cols


def quantise(field: np.ndarray) -> np.ndarray:
    """Normalise against percentiles and quantise to 256 levels.

    Quantising here rather than at the end is deliberate. This array is the cached artefact, it is
    a few tens of kilobytes, and a poster regenerated from it is byte for byte the poster that was
    proofed. A cached float field would be larger and would carry precision that the 256 entry
    ramp throws away anyway.
    """
    low = float(np.percentile(field, LOW_PERCENTILE))
    high = float(np.percentile(field, HIGH_PERCENTILE))
    if high - low < 1e-12:
        return np.zeros(field.shape, dtype=np.uint8)
    scaled = (field - low) / (high - low)
    np.clip(scaled, 0.0, 1.0, out=scaled)
    return np.rint(scaled * (LEVELS - 1)).astype(np.uint8)


def run_field(params: Params, sheet: Sheet, long_side: int, steps: int, seed: int) -> Run:
    return simulate(params, size=grid_for(sheet, long_side), steps=steps, seed=seed)


def ramp_image(levels: np.ndarray, size: tuple[int, int], ramp: Ramp) -> Image.Image:
    """Resample the scalar to the canvas, then look the ink up. In that order."""
    scalar = Image.fromarray(levels, mode="L").resize(size, Image.BICUBIC)
    index = np.array(scalar, dtype=np.uint8)
    table = np.array(ramp.table(LEVELS), dtype=np.uint8)
    planes = table[index]  # (h, w, 4), every row of `table` obeys the coverage limit
    return Image.merge("CMYK", [Image.fromarray(planes[:, :, i], mode="L") for i in range(4)])


def plate_box(sheet: Sheet) -> tuple[int, int, int, int]:
    """Where the caption sits. Bottom left of the safe area, never touching its edge."""
    left, top, right, bottom = sheet.safe_box
    width = right - left
    height = bottom - top
    plate_w = int(width * 0.62)
    plate_h = max(48, int(height * 0.075))
    margin = max(8, int(height * 0.012))
    x0 = left + margin
    y1 = bottom - margin
    return x0, y1 - plate_h, x0 + plate_w, y1


def plate_masks(width: int, height: int, lines: tuple[str, str],
                resample=Image.BOX) -> tuple[np.ndarray, np.ndarray]:
    """Draw the plate and the type at PLATE_SUPERSAMPLE and reduce them to blend weights.

    Carried in mode F rather than mode L on purpose. Pillow clamps an 8 bit result to 0..255,
    which would hide an overshooting filter rather than let it show, and a check that passes
    because the type is too narrow to hold the error is not a check.
    """
    scale = PLATE_SUPERSAMPLE
    big = Image.new("L", (width * scale, height * scale), 0)
    ImageDraw.Draw(big).rectangle((0, 0, width * scale - 1, height * scale - 1), fill=255)

    font_path = find_font()
    pad = int(height * scale * 0.16)
    size_a = max(8, int((height * scale - 2 * pad) * 0.46))
    size_b = max(7, int(size_a * 0.62))
    # A right margin the same width as the left one. Type is fitted to what is left, because the
    # mask clips rather than complains and a clipped caption still looks like a caption.
    available = width * scale - 2 * pad
    font_a = fit_font(font_path, lines[0], available, size_a)
    font_b = fit_font(font_path, lines[1], available, size_b)
    second_line_top = pad + int(size_a * 1.25)
    bottom = second_line_top + font_b.getbbox(lines[1])[3]
    if bottom > height * scale:
        raise ValueError(
            f"the two caption lines are {bottom} px tall and the plate is {height * scale}. "
            f"They would be cut off along the bottom edge"
        )
    text = Image.new("L", big.size, 0)
    text_draw = ImageDraw.Draw(text)
    text_draw.text((pad, pad), lines[0], font=font_a, fill=255)
    text_draw.text((pad, second_line_top), lines[1], font=font_b, fill=255)

    reduce = lambda source: np.asarray(  # noqa: E731
        source.convert("F").resize((width, height), resample), dtype=np.float32) / 255.0
    return reduce(big), reduce(text)


def draw_plate(image: Image.Image, box: tuple[int, int, int, int], lines: tuple[str, str],
               plate_ink: Ink = PAPER, text_ink: Ink = RICH_BLACK,
               resample=Image.BOX) -> None:
    """Composite the caption over the pattern, supersampled and box downsampled.

    The mask is drawn at PLATE_SUPERSAMPLE and reduced with BOX, then used as a blend weight
    between two mixes that each obey the coverage limit. A box reduction is an average, so every
    weight lands in 0..1 and every blended pixel lands between the two mixes.

    The mask is carried in mode F rather than mode L on purpose. Pillow clamps an 8 bit result to
    0..255, which would hide an overshooting filter instead of letting it show, and a check that
    passes because the type is too narrow to hold the error is not a check. In F the overshoot
    survives, so Lanczos here produces weights outside 0..1, which is an extrapolation past both
    endpoint mixes rather than a blend between them. `tests/test_art.py` measures that: the same
    plate drawn with Lanczos puts ink on the sheet heavier than anything it was blended from.
    """
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    plate_mask, type_mask = plate_masks(width, height, lines, resample)
    # A second line of defence, and it is only that. It keeps type inside the plate, and it also
    # happens to clip a weight above one back to one. Correctness comes from the filter.
    type_mask = np.minimum(type_mask, plate_mask)

    tile = np.array(image.crop(box), dtype=np.float32)
    plate_rgba = np.array(plate_ink.bytes, dtype=np.float32)
    text_rgba = np.array(text_ink.bytes, dtype=np.float32)
    blended = tile + (plate_rgba - tile) * plate_mask[:, :, None]
    blended = blended + (text_rgba - blended) * type_mask[:, :, None]
    out = np.rint(np.clip(blended, 0, 255)).astype(np.uint8)
    image.paste(Image.merge("CMYK", [Image.fromarray(out[:, :, i], mode="L") for i in range(4)]),
                box)


def compose(levels: np.ndarray, sheet: Sheet, ramp_name: str,
            caption: tuple[str, str]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """The full poster from a cached quantised field. Returns the image and the focal box."""
    ramp = get_ramp(ramp_name)
    image = ramp_image(levels, sheet.size, ramp)
    box = plate_box(sheet)
    draw_plate(image, box, caption)
    return image, box
