"""The poster line: which regimes get printed, and the cached fields that regenerate them.

A full print file is enormous and does not belong in a repository. What is committed instead is
the quantised simulation field, a few tens of kilobytes of zlib inside `data/posters.json`, plus
the parameters that produce it and the digest of the print file it produces. `scripts/verify.sh`
regenerates rather than reads: it reruns one simulation from its parameters and requires the cached
field back exactly, then renders the full print file from that field and requires the recorded
digest back exactly. Nothing large is stored and nothing is taken on trust.

Two of the five posters come from regimes that never settle. They are marked as such in the
manifest, on the caption plate and on the page, because a snapshot of a moving pattern is a
different image at a different step count and saying otherwise would be the whole failure mode
this project is supposed to avoid.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import zlib

import numpy as np

from .art import compose, quantise, run_field
from .classify import classify
from .gs import Params
from .press import check, find_profile, ink_percent, save_print
from .spec import parse_size

# The long side of the poster simulation grid. The pattern wavelength is around twelve cells, so
# at this grid a feature lands near an inch on the finished sheet, which is the scale a poster
# wants. Larger grids take proportionally longer to settle and buy detail nobody standing in
# front of a poster can resolve.
POSTER_LONG_SIDE = 144
POSTER_STEPS = 200_000
POSTER_WINDOW = 5_000
POSTER_SIZE = "11x14"
POSTER_DPI = 300

# (name, feed, kill, seed, ramp). The parameter pairs are taken from the regime map, one per
# regime, and `scripts/verify.sh` checks that they still sit where the map says they do.
PLAN = (
    ("colony", 0.031667, 0.063750, 3, "cyanotype"),
    ("thicket", 0.055000, 0.065625, 1, "ferric"),
    ("solder", 0.065000, 0.061875, 2, "chlorophyll"),
    ("division", 0.021667, 0.058125, 5, "ferric"),
    ("weather", 0.018333, 0.045000, 4, "process"),
)


def encode_field(levels: np.ndarray) -> str:
    """Quantised field to text. Text rather than a binary file so the privacy scan can read it.

    zlib rather than gzip because a gzip header carries a timestamp, and a byte of the current
    clock inside a committed artefact makes the artefact different on every regeneration.
    """
    payload = zlib.compress(levels.tobytes(), 9)
    return base64.b64encode(payload).decode("ascii")


def decode_field(text: str, rows: int, cols: int) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(text))
    if len(raw) != rows * cols:
        raise ValueError(f"the cached field is {len(raw)} bytes, and {rows}x{cols} needs "
                         f"{rows * cols}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def caption(entry: dict) -> tuple[str, str]:
    settled = "settled" if entry["settled"] else f"NOT SETTLED, step {entry['steps']:,}"
    return (
        f"F {entry['feed']:.4f}   k {entry['kill']:.4f}",
        f"gray-scott {entry['label']} / {settled} / seed {entry['seed']} / {entry['ramp']}",
    )


def build_entry(name: str, feed: float, kill: float, seed: int, ramp: str) -> dict:
    """Run the simulation, quantise, and record everything needed to rebuild the print file."""
    sheet = parse_size(POSTER_SIZE, POSTER_DPI)
    run = run_field(Params(feed, kill), sheet, POSTER_LONG_SIDE, POSTER_STEPS, seed)
    metrics = classify(run)
    levels = quantise(run.v)
    return {
        "name": name, "feed": feed, "kill": kill, "seed": seed, "ramp": ramp,
        "size": POSTER_SIZE, "dpi": POSTER_DPI, "long_side": POSTER_LONG_SIDE,
        "steps": POSTER_STEPS, "window": POSTER_WINDOW,
        "rows": int(levels.shape[0]), "cols": int(levels.shape[1]),
        "label": metrics.label, "settled": bool(metrics.settled),
        "rel_residual": metrics.rel_residual, "components": metrics.components,
        "circularity": metrics.circularity, "anisotropy": metrics.anisotropy,
        "wavelength": metrics.wavelength,
        "field_sha256": digest(levels.tobytes()),
        "field": encode_field(levels),
    }


def render(entry: dict):
    """The print image and its focal box, from the cached field alone."""
    sheet = parse_size(entry["size"], entry["dpi"])
    levels = decode_field(entry["field"], entry["rows"], entry["cols"])
    return sheet, *compose(levels, sheet, entry["ramp"], caption(entry))


def write_poster(entry: dict, out_dir: str, profile_path: str | None = None) -> dict:
    sheet, image, focal = render(entry)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{entry['name']}.tif")
    written = save_print(image, sheet, path, profile_path or find_profile())
    report = check(path, sheet, focal)
    report["bytes"] = written["bytes"]
    report["name"] = entry["name"]
    report["file"] = os.path.basename(path)
    report["print_sha256"] = digest(np.array(image).tobytes())
    report["focal"] = list(focal)
    return report


def print_digest(entry: dict) -> tuple[str, int]:
    """The digest of the CMYK pixels and the peak coverage, without writing a file."""
    _, image, _ = render(entry)
    return digest(np.array(image).tobytes()), int(ink_percent(image).max())


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def save(data: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, sort_keys=True)
        handle.write("\n")
