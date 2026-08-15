"""Export to a print file, and the checks a printer would run on it.

Every check here is a real rejection reason and none of them is visible on screen. The set is the
one `pressline` arrived at, reused rather than rediscovered.

One thing is different in this project and it is worth being explicit about, because it is what
keeps the coverage limit safe on an image built from a continuous field. The field is resampled
FIRST, as a scalar, and mapped to ink AFTERWARDS through a ramp whose stops are all under the
limit. Coverage is linear in the four channels, so a ramp checked at its stops is checked
everywhere between them, and the resampling filter used on the scalar cannot affect that at all.
Where ink itself is resampled, which happens once, on the tile under the caption plate, the filter
is BOX. Lanczos there would overshoot: it has negative lobes, an average of values each under the
limit stays under it and a Lanczos kernel is not an average. `tests/test_press.py` measures that
rather than asserting it.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageCms

from .spec import MAX_TAC, Sheet

# Ghostscript ships a redistributable CMYK profile. Not vendored: an ICC profile is a licensed
# artefact and this repository does not have the right to hand out somebody else's.
PROFILE_PATHS = (
    "/usr/share/color/icc/ghostscript/default_cmyk.icc",
    "/usr/share/ghostscript/iccprofiles/default_cmyk.icc",
    "/usr/share/color/icc/colord/CMYK.icc",
)


def find_profile() -> str:
    for path in PROFILE_PATHS:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "no CMYK ICC profile found. Install ghostscript (apt install ghostscript), or pass "
        "--profile with one. Checked: " + ", ".join(PROFILE_PATHS)
    )


def ink_percent(image: Image.Image) -> np.ndarray:
    """Total area coverage per pixel, as a percentage."""
    return np.array(image).astype(np.int32).sum(axis=2) * 100 // 255


def save_print(image: Image.Image, sheet: Sheet, path: str, profile_path: str) -> dict:
    if image.mode != "CMYK":
        raise ValueError(f"a print file must be CMYK, this is {image.mode}")
    with open(profile_path, "rb") as handle:
        profile = handle.read()
    image.save(path, format="TIFF", compression="tiff_lzw",
               dpi=(sheet.dpi, sheet.dpi), icc_profile=profile)
    return {"path": path, "bytes": os.path.getsize(path)}


def check(path: str, sheet: Sheet, focal: tuple, max_tac: int = MAX_TAC) -> dict:
    """Open the written file and measure it. Nothing here trusts what was handed to the writer."""
    with Image.open(path) as opened:
        image = opened.convert("CMYK") if opened.mode != "CMYK" else opened.copy()
        mode = opened.mode
        dpi = opened.info.get("dpi")
        icc = opened.info.get("icc_profile")

    problems = []
    if mode != "CMYK":
        problems.append(f"the file is {mode}, and a press needs CMYK")
    if image.size != sheet.size:
        problems.append(f"the file is {image.size[0]}x{image.size[1]} px, the sheet with bleed "
                        f"is {sheet.size[0]}x{sheet.size[1]}")
    if not dpi or int(round(dpi[0])) != sheet.dpi or int(round(dpi[1])) != sheet.dpi:
        problems.append(f"the file says {dpi} dpi, not {sheet.dpi}. Without it the press has to "
                        f"guess the physical size")
    if not icc:
        problems.append("no colour profile is embedded, so the ink values are uninterpretable")

    tac = ink_percent(image)
    over = int(np.count_nonzero(tac > max_tac))
    if over:
        problems.append(f"{over} pixel(s) carry more than {max_tac}% ink, peaking at "
                        f"{int(tac.max())}%")

    # Bleed. The classic failure is artwork that stops on the trim line, which prints as a white
    # hairline wherever the cut wanders outward.
    left, top, right, bottom = sheet.trim_box
    ring = np.concatenate([
        tac[:top].reshape(-1), tac[bottom:].reshape(-1),
        tac[top:bottom, :left].reshape(-1), tac[top:bottom, right:].reshape(-1),
    ])
    inner_edge = np.concatenate([
        tac[top:top + 2].reshape(-1), tac[bottom - 2:bottom].reshape(-1),
        tac[top:bottom, left:left + 2].reshape(-1), tac[top:bottom, right - 2:right].reshape(-1),
    ])
    if ring.size and abs(float(ring.mean()) - float(inner_edge.mean())) > 12:
        problems.append(
            f"the bleed carries {ring.mean():.0f}% ink where the artwork at the trim line carries "
            f"{inner_edge.mean():.0f}%, so the artwork does not run past the cut"
        )

    sleft, stop, sright, sbottom = sheet.safe_box
    fl, ft, fr, fb = focal
    if not (sleft <= fl and stop <= ft and fr <= sright and fb <= sbottom):
        problems.append(f"the caption plate {focal} reaches outside the safe area "
                        f"{sheet.safe_box} and a wandering trim could clip it")

    return {
        "mode": mode,
        "size": list(image.size),
        # TIFF stores resolution as a rational, which is not a JSON number.
        "dpi": [float(v) for v in dpi] if dpi else None,
        "profile_bytes": len(icc) if icc else 0,
        "max_tac": int(tac.max()),
        "mean_tac": int(tac.mean()),
        "over_tac_pixels": over,
        "bleed_ink": round(float(ring.mean()), 1),
        "trim_edge_ink": round(float(inner_edge.mean()), 1),
        "problems": problems,
    }


def soft_proof(image: Image.Image, profile_path: str) -> Image.Image:
    """What the ink will look like, converted back for a screen.

    Not the same as picking the colour on a screen in the first place, which is the point: a
    colour the press cannot reach comes back changed, and seeing that before printing is the whole
    reason to proof. The caller drops the profile the conversion attaches, because
    `ImageCms.createProfile` stamps a creation time into it and two identical runs would otherwise
    produce different bytes. pressline found that one with a page staleness check.
    """
    cmyk = ImageCms.getOpenProfile(profile_path)
    srgb = ImageCms.createProfile("sRGB")
    out = ImageCms.profileToProfile(image, cmyk, srgb, outputMode="RGB")
    out.info.pop("icc_profile", None)
    return out
