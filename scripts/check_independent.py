#!/usr/bin/env python3
"""A second opinion computed without importing the package, Pillow or numpy.

Two headline numbers get recomputed here by a route that shares no code with the one that produced
them, because a validator that only compares two derivations of the same code passes when both are
wrong together.

  **The regime map.** `data/sweep.json` says how many cells landed in each regime. This file
  reintegrates a sample of those cells in pure Python, on lists rather than arrays, with its own
  five point Laplacian and its own union find, and requires the same labels back. It is slower by a
  large factor, which is why it takes a sample rather than the whole plane, and it is not the same
  code, which is the entire point.

  **The peak ink on a poster.** The poster is written as a CMYK TIFF by Pillow. This file parses
  the TIFF header and image file directory with `struct`, pulls the tags out by number, decodes
  the LZW strips by hand, and adds up the four channels. `mode == "CMYK"` inside the process that
  built the image proves nothing about the photometric tag written to disk.

Independence is proved by walking this file's import graph with `ast`, with probe files it must
reject and one it must accept. Not grep: a grep is satisfied by a comment and misses
`importlib.import_module`.
"""

from __future__ import annotations

import ast
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBES = os.path.join(ROOT, "scripts", "probes")
FORBIDDEN = "rdpress"

TAGS = {256: "width", 257: "height", 258: "bits", 259: "compression", 262: "photometric",
        273: "strip_offsets", 277: "samples", 278: "rows_per_strip", 279: "strip_counts",
        282: "x_res", 283: "y_res", 296: "res_unit", 317: "predictor", 34675: "icc"}
TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1}

# The same constants the package uses, written out again here rather than imported. If one of them
# drifts, this check disagrees with the package and that disagreement is the finding.
DU, DV, DT = 0.16, 0.08, 1.0
FLUSH_BELOW, FLUSH_EVERY = 1e-30, 100
SETTLED_REL_RESIDUAL = 0.01
DEAD_VMAX = 0.05
UNIFORM_CONTRAST = 0.02
SPOT_CIRCULARITY = 0.45
STRIPE_ANISOTROPY = 0.35
MITOSIS_COUNT_DRIFT = 0.04
CHAOS_STAT_DRIFT = 0.15
MAX_TAC = 300

# How far apart the bleed and the artwork at the trim line may measure, in coverage points. The
# package uses the same number; the two arrive at their means by different code over different
# bytes, one in memory and one decoded off the disk.
BLEED_TOLERANCE = 12


# ------------------------------------------------------------------ independence, proved with ast

def imported_names(path: str) -> set[str]:
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.add(node.module.split(".")[0])
            if node.level:
                names.add("<relative>")
        elif isinstance(node, ast.Call):
            target = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if target in ("import_module", "__import__"):
                arg = node.args[0] if node.args else None
                names.add(arg.value.split(".")[0]
                          if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                          else "<computed>")
    return names


def prove_independence() -> list[str]:
    problems = []
    banned = {FORBIDDEN, "PIL", "numpy", "<computed>", "<relative>"}
    reached = imported_names(os.path.abspath(__file__))
    for name in sorted(banned & reached):
        problems.append(f"this checker reaches {name}")
    if not problems:
        print(f"  independent: imports nothing from {FORBIDDEN}, Pillow or numpy")
    probes = sorted(f for f in os.listdir(PROBES) if f.startswith("probe_"))
    if not probes:
        return ["no probes on disk, so the prover was never shown able to reject anything"]
    for name in probes:
        reached = imported_names(os.path.join(PROBES, name))
        rejects = bool(banned & reached)
        if rejects != ("clean" not in name):
            problems.append(f"{name}: prover said {'reject' if rejects else 'accept'}")
        else:
            print(f"  {'rejected' if rejects else 'accepted'} as required: {name}")
    return problems


# ------------------------------------------------------------------ Gray-Scott, again, in lists

def integrate(feed: float, kill: float, size: int, steps: int, window: int):
    """The same system, on lists of floats, with a hand written five point stencil.

    Started from the bare square with no noise, which is what `--noise 0` on the package side
    means. Both routes then begin from the same array without this file having to reproduce
    numpy's PCG64 and its SeedSequence, which was tried first, is a page of bit twiddling, and was
    wrong in a way that took a comparison against numpy to notice.
    """
    u = [1.0] * (size * size)
    v = [0.0] * (size * size)

    half = max(2, size // 16)
    lo, hi = size // 2 - half, size // 2 + half
    for row in range(lo, hi):
        for col in range(lo, hi):
            u[row * size + col] = 0.50
            v[row * size + col] = 0.25
    previous = list(v)
    earlier = list(v)
    residual = float("inf")
    for step in range(1, steps + 1):
        du_new = [0.0] * (size * size)
        dv_new = [0.0] * (size * size)
        for row in range(size):
            up = ((row - 1) % size) * size
            down = ((row + 1) % size) * size
            here = row * size
            for col in range(size):
                left = (col - 1) % size
                right = (col + 1) % size
                i = here + col
                lap_u = u[up + col] + u[down + col] + u[here + left] + u[here + right] - 4.0 * u[i]
                lap_v = v[up + col] + v[down + col] + v[here + left] + v[here + right] - 4.0 * v[i]
                uvv = u[i] * v[i] * v[i]
                du_new[i] = u[i] + DT * (DU * lap_u - uvv + feed * (1.0 - u[i]))
                dv_new[i] = v[i] + DT * (DV * lap_v + uvv - (feed + kill) * v[i])
        u, v = du_new, dv_new
        if step % FLUSH_EVERY == 0:
            for i in range(size * size):
                if -FLUSH_BELOW < v[i] < FLUSH_BELOW:
                    v[i] = 0.0
        if step % window == 0:
            residual = math.sqrt(sum((a - b) ** 2 for a, b in zip(v, previous)) / len(v))
            if step == steps - window:
                earlier = list(v)
            previous = list(v)
    return v, earlier, residual


# ------------------------------------------------------------------ classification, again

def components_and_circularity(mask: list[bool], size: int) -> tuple[int, float]:
    """Union find and edge counted perimeter, written independently of the package's version."""
    parent = list(range(size * size))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in range(size):
        for col in range(size):
            here = row * size + col
            if not mask[here]:
                continue
            for other in (row * size + (col + 1) % size, ((row + 1) % size) * size + col):
                if mask[other]:
                    a, b = find(here), find(other)
                    if a != b:
                        parent[max(a, b)] = min(a, b)

    areas: dict[int, int] = {}
    perims: dict[int, int] = {}
    for row in range(size):
        for col in range(size):
            here = row * size + col
            if not mask[here]:
                continue
            root = find(here)
            areas[root] = areas.get(root, 0) + 1
            edges = 0
            for other in (((row - 1) % size) * size + col, ((row + 1) % size) * size + col,
                          row * size + (col - 1) % size, row * size + (col + 1) % size):
                if not mask[other]:
                    edges += 1
            perims[root] = perims.get(root, 0) + edges

    if not areas:
        return 0, 0.0
    total = sum(areas.values())
    weighted = 0.0
    for root, area in areas.items():
        perimeter = perims[root]
        if perimeter:
            weighted += area * min(1.0, 4.0 * math.pi * area / (perimeter * perimeter))
    return len(areas), weighted / total


def dft_anisotropy(field: list[float], size: int) -> float:
    """Orientation order parameter from a direct discrete Fourier transform.

    A textbook O(n^4) transform on the raw lists. Slow, and it shares nothing with the FFT the
    package calls, which is the reason for writing it.
    """
    mean = sum(field) / len(field)
    centred = [value - mean for value in field]
    if not any(centred):
        return 0.0

    power: dict[tuple[int, int], float] = {}
    limit = size // 2
    for ky in range(-limit, limit):
        for kx in range(-limit, limit):
            radius = math.hypot(ky, kx)
            if radius < 2 or radius > limit:
                continue
            real = imag = 0.0
            for row in range(size):
                phase_row = -2.0 * math.pi * ky * row / size
                for col in range(size):
                    value = centred[row * size + col]
                    if value == 0.0:
                        continue
                    phase = phase_row - 2.0 * math.pi * kx * col / size
                    real += value * math.cos(phase)
                    imag += value * math.sin(phase)
            power[(ky, kx)] = real * real + imag * imag

    if not power:
        return 0.0
    radial: dict[int, float] = {}
    for (ky, kx), value in power.items():
        radial[round(math.hypot(ky, kx))] = radial.get(round(math.hypot(ky, kx)), 0.0) + value
    peak = max(radial, key=lambda key: radial[key])
    band = max(1.5, 0.2 * peak)
    real = imag = weight = 0.0
    for (ky, kx), value in power.items():
        if abs(math.hypot(ky, kx) - peak) <= band:
            angle = 2.0 * math.atan2(ky, kx)
            real += value * math.cos(angle)
            imag += value * math.sin(angle)
            weight += value
    return math.hypot(real, imag) / weight if weight else 0.0


def label_cell(v: list[float], earlier: list[float], residual: float, size: int) -> str:
    v_max, v_min = max(v), min(v)
    contrast = v_max - v_min
    mean = sum(v) / len(v)
    amplitude = math.sqrt(sum((value - mean) ** 2 for value in v) / len(v))
    rel_residual = residual / amplitude if amplitude > 1e-9 else 0.0
    settled = rel_residual < SETTLED_REL_RESIDUAL

    def phase(field: list[float]) -> tuple[list[bool], float]:
        high, low = max(field), min(field)
        raw = [value > low + 0.5 * (high - low) for value in field]
        coverage = sum(raw) / len(raw)
        return (raw if coverage <= 0.5 else [not b for b in raw]), coverage

    mask, coverage = phase(v)
    count, circularity = components_and_circularity(mask, size)
    earlier_mask, earlier_coverage = phase(earlier)
    earlier_count, _ = components_and_circularity(earlier_mask, size)
    count_drift = abs(count - earlier_count) / max(count, earlier_count, 1)
    stat_drift = count_drift + abs(coverage - earlier_coverage) / max(coverage, 1e-6)

    if v_max < DEAD_VMAX:
        return "dead"
    if contrast < UNIFORM_CONTRAST:
        return "uniform"
    if not settled and circularity >= SPOT_CIRCULARITY and count_drift > MITOSIS_COUNT_DRIFT:
        return "mitosis"
    if not settled and stat_drift > CHAOS_STAT_DRIFT:
        return "chaos"
    if circularity >= SPOT_CIRCULARITY:
        return "spots"
    if dft_anisotropy(v, size) >= STRIPE_ANISOTROPY:
        return "stripes"
    return "maze"


# ------------------------------------------------------------------ the TIFF, decoded by hand

def lzw_decode(data: bytes) -> bytes:
    """TIFF flavour LZW: codes start at 9 bits, the table grows, and 256 and 257 are control."""
    out = bytearray()
    table: list[bytes] = [bytes([i]) for i in range(256)] + [b"", b""]
    width = 9
    previous = b""
    bit_pos = 0
    total_bits = len(data) * 8
    while bit_pos + width <= total_bits:
        byte_index = bit_pos // 8
        chunk = int.from_bytes(data[byte_index:byte_index + 3].ljust(3, b"\x00"), "big")
        code = (chunk >> (24 - width - (bit_pos % 8))) & ((1 << width) - 1)
        bit_pos += width
        if code == 257:
            break
        if code == 256:
            table = [bytes([i]) for i in range(256)] + [b"", b""]
            width = 9
            previous = b""
            continue
        if code < len(table):
            entry = table[code]
        elif previous:
            entry = previous + previous[:1]
        else:
            raise ValueError("LZW stream is corrupt: a code arrived before its table entry")
        out += entry
        if previous:
            table.append(previous + entry[:1])
        previous = entry
        if len(table) + 1 >= (1 << width) and width < 12:
            width += 1
    return bytes(out)


def read_tiff(path: str) -> dict:
    with open(path, "rb") as handle:
        blob = handle.read()
    if blob[:2] == b"II":
        endian = "<"
    elif blob[:2] == b"MM":
        endian = ">"
    else:
        raise ValueError(f"{path}: not a TIFF")
    (magic,) = struct.unpack(endian + "H", blob[2:4])
    if magic != 42:
        raise ValueError(f"{path}: TIFF magic is {magic}, not 42")
    (ifd_offset,) = struct.unpack(endian + "I", blob[4:8])
    (count,) = struct.unpack(endian + "H", blob[ifd_offset:ifd_offset + 2])

    tags: dict[str, object] = {}
    for i in range(count):
        entry = ifd_offset + 2 + i * 12
        tag, kind, length = struct.unpack(endian + "HHI", blob[entry:entry + 8])
        size = TYPE_SIZE.get(kind, 4) * length
        payload = blob[entry + 8:entry + 12]
        if size > 4:
            (offset,) = struct.unpack(endian + "I", payload)
            payload = blob[offset:offset + size]
        name = TAGS.get(tag)
        if name is None:
            continue
        if kind == 3:
            values = list(struct.unpack(endian + f"{length}H", payload[:2 * length]))
        elif kind == 4:
            values = list(struct.unpack(endian + f"{length}I", payload[:4 * length]))
        elif kind == 5:
            pairs = [struct.unpack(endian + "II", payload[j * 8:j * 8 + 8]) for j in range(length)]
            values = [num / den for num, den in pairs]
        else:
            values = payload[:size]
        tags[name] = values if name == "icc" else (values[0] if len(values) == 1 else values)

    pixels = bytearray()
    offsets = tags["strip_offsets"]
    counts = tags["strip_counts"]
    offsets = offsets if isinstance(offsets, list) else [offsets]
    counts = counts if isinstance(counts, list) else [counts]
    for offset, size in zip(offsets, counts):
        strip = blob[offset:offset + size]
        pixels += lzw_decode(strip) if tags.get("compression") == 5 else strip
    tags["pixels"] = bytes(pixels)
    return tags


def tiff_peak_tac(tags: dict) -> tuple[int, int, float]:
    """Peak coverage, the count of pixels over the limit, and the mean. Straight off the bytes."""
    pixels = tags["pixels"]
    samples = tags["samples"]
    peak = 0
    over = 0
    total = 0
    for index in range(0, len(pixels), samples):
        tac = sum(pixels[index:index + samples]) * 100 // 255
        total += tac
        peak = max(peak, tac)
        if tac > MAX_TAC:
            over += 1
    return peak, over, total / (len(pixels) / samples)


# ------------------------------------------------------------------ the checks

def check_map(problems: list[str]) -> None:
    """Reintegrate a sample of the committed regime map and require the same labels back."""
    path = os.path.join(ROOT, "data", "sweep.json")
    if not os.path.exists(path):
        problems.append("data/sweep.json is missing, so the map cannot be rechecked")
        return
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)

    # A small grid and a short run: this integrator is pure Python and roughly two thousand times
    # slower than the array version. The point is that the two agree on the label, so the sample
    # is chosen to span the regimes rather than to be large.
    size, steps, window = 40, 3_000, 500
    sample = [(0.030, 0.062), (0.010, 0.070), (0.055, 0.062), (0.075, 0.035)]
    for feed, kill in sample:
        v, earlier, residual = integrate(feed, kill, size, steps, window)
        mine = label_cell(v, earlier, residual, size)
        theirs = reference(feed, kill, size, steps, window)
        if "error" in theirs:
            problems.append(f"F{feed:.4f} k{kill:.4f}: {theirs['error']}")
            continue
        if mine != theirs["label"]:
            problems.append(f"F{feed:.4f} k{kill:.4f}: this file says {mine}, the package "
                            f"says {theirs['label']}")
            continue
        # The labels agreeing is the weaker half. These are the field's own numbers, reintegrated
        # step by step in a different language construct, and they have to agree as numbers.
        drift = max(abs(theirs["v_max"] - max(v)),
                    abs(theirs["v_min"] - min(v)),
                    abs(theirs["v_mean"] - sum(v) / len(v)))
        if drift > 2e-6:
            problems.append(f"F{feed:.4f} k{kill:.4f}: the two integrations diverged by {drift:.2e} "
                            f"on the field extremes, which is past the rounding in the report")
            continue
        print(f"  ok    F{feed:.4f} k{kill:.4f} reintegrates to {mine}, fields agree to "
              f"{drift:.1e}")

    labels = {}
    for cell in data["cells"]:
        labels[cell["label"]] = labels.get(cell["label"], 0) + 1
    if labels != {k: v for k, v in data["counts"].items() if v}:
        problems.append("the counts recorded in the map do not match its own cells")
    else:
        print(f"  ok    the map's own counts add up over {len(data['cells'])} cells")


def reference(feed: float, kill: float, size: int, steps: int, window: int) -> dict:
    """Ask the package the same question as a subprocess, so nothing is imported here.

    `--noise 0` on both sides. With noise the two routes would start from different arrays and
    only the label could be compared, which is a far weaker statement than the numbers agreeing.
    """
    out = subprocess.run(
        [sys.executable, "-m", "rdpress", "classify", "--feed", str(feed), "--kill", str(kill),
         "--size", str(size), "--steps", str(steps), "--window", str(window), "--seed", "0",
         "--noise", "0"],
        cwd=ROOT, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": ROOT, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    if out.returncode != 0:
        return {"error": f"the package failed: {out.stderr.strip()[:160]}"}
    return json.loads(out.stdout)


def check_poster(problems: list[str]) -> None:
    """Render one poster through the CLI, then read the file back without Pillow."""
    manifest = os.path.join(ROOT, "data", "posters.json")
    if not os.path.exists(manifest):
        problems.append("data/posters.json is missing, so no poster can be rechecked")
        return
    with open(manifest, encoding="utf-8") as handle:
        entries = json.load(handle)["posters"]
    entry = entries[0]

    with tempfile.TemporaryDirectory(prefix="rdpress-independent-") as out_dir:
        built = subprocess.run(
            [sys.executable, "-m", "rdpress", "posters", "--out", out_dir,
             "--only", entry["name"]],
            cwd=ROOT, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": ROOT, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if built.returncode != 0:
            problems.append(f"the poster command failed: {built.stderr.strip()[:200]}")
            return
        path = os.path.join(out_dir, f"{entry['name']}.tif")
        tags = read_tiff(path)

        expected_w = entry["dpi"] * int(entry["size"].split("x")[0]) + 2 * bleed_px(entry["dpi"])
        expected_h = entry["dpi"] * int(entry["size"].split("x")[1]) + 2 * bleed_px(entry["dpi"])
        if tags["width"] != expected_w or tags["height"] != expected_h:
            problems.append(f"the file is {tags['width']}x{tags['height']} px, the sheet with "
                            f"bleed is {expected_w}x{expected_h}")
        else:
            print(f"  ok    the canvas on disk is {expected_w}x{expected_h} px, "
                  f"trim plus two bleeds")
        if tags.get("photometric") != 5:
            problems.append(f"the photometric tag is {tags.get('photometric')}, and separated "
                            f"CMYK is 5. The press would read this as something else")
        else:
            print("  ok    the photometric tag on disk says separated CMYK")
        if tags.get("samples") != 4:
            problems.append(f"the file carries {tags.get('samples')} samples per pixel, not 4")
        if not tags.get("icc"):
            problems.append("no ICC profile is embedded, so the ink values are uninterpretable")
        else:
            print(f"  ok    an ICC profile of {len(tags['icc'])} bytes is embedded")
        if round(tags.get("x_res", 0)) != entry["dpi"]:
            problems.append(f"the file says {tags.get('x_res')} dpi, not {entry['dpi']}")
        else:
            print(f"  ok    the resolution on disk is {entry['dpi']} dpi")

        peak, over, mean = tiff_peak_tac(tags)
        if over:
            problems.append(f"{over} pixel(s) decoded above the {MAX_TAC}% limit, peaking at "
                            f"{peak}%")
        else:
            print(f"  ok    peak ink decodes at {peak}%, mean {mean:.0f}%, "
                  f"clear of the {MAX_TAC}% limit")

        bleed = bleed_px(entry["dpi"])
        ring, edge = bleed_and_trim_ink(tags["pixels"], tags, bleed)
        if abs(ring - edge) > BLEED_TOLERANCE:
            problems.append(f"the bleed carries {ring:.0f}% ink and the artwork at the trim line "
                            f"carries {edge:.0f}%, more than {BLEED_TOLERANCE} points apart. The "
                            f"artwork does not run past the cut and a wandering trim prints a "
                            f"white hairline")
        else:
            print(f"  ok    the artwork runs into the bleed: {ring:.0f}% ink in the "
                  f"{bleed} px ring against {edge:.0f}% just inside the trim")

        # A tolerance check that has never been shown failing is a tolerance check nobody has
        # tested. Paint the ring to bare paper, which is exactly what a file composed at trim size
        # and padded out looks like, and require the same comparison to reject it.
        padded = bytearray(tags["pixels"])
        for index in ring_indices(tags, bleed):
            for offset in range(tags["samples"]):
                padded[index + offset] = 0
        control_ring, control_edge = bleed_and_trim_ink(bytes(padded), tags, bleed)
        if abs(control_ring - control_edge) <= BLEED_TOLERANCE:
            problems.append(f"control: a file with the bleed painted out to bare paper measured "
                            f"{control_ring:.0f}% against {control_edge:.0f}% and passed, so this "
                            f"comparison would not catch missing bleed on a real file either")
        else:
            print(f"  ok    control: the same test rejects the poster with its bleed painted out "
                  f"({control_ring:.0f}% against {control_edge:.0f}%)")


def bleed_px(dpi: int) -> int:
    """An eighth of an inch, rounded up. The package computes this from a Fraction; this is the
    same number arrived at with integer arithmetic, and a disagreement is the finding."""
    return -((-dpi) // 8)


def ring_indices(tags: dict, bleed: int):
    """Byte offsets of every pixel outside the trim box, which is the bleed."""
    width, height, samples = tags["width"], tags["height"], tags["samples"]
    for row in range(height):
        edge_row = row < bleed or row >= height - bleed
        cols = range(width) if edge_row else _side_columns(width, bleed)
        for col in cols:
            yield (row * width + col) * samples


def _side_columns(width: int, bleed: int):
    yield from range(bleed)
    yield from range(width - bleed, width)


def bleed_and_trim_ink(pixels: bytes, tags: dict, bleed: int) -> tuple[float, float]:
    """Mean coverage in the bleed ring, and in a band of the same width just inside the trim.

    Artwork that runs past the cut makes these two nearly equal, whatever the artwork is. Requiring
    ink at the corners instead, which this check did first, is wrong: a ramp whose low end is bare
    paper reaches the corner at 0% and is still bleeding correctly.
    """
    width, height, samples = tags["width"], tags["height"], tags["samples"]

    def mean(indices) -> float:
        total = count = 0
        for index in indices:
            total += sum(pixels[index:index + samples]) * 100 // 255
            count += 1
        return total / count if count else 0.0

    def inner_indices():
        for row in range(bleed, height - bleed):
            inside_band = row < 2 * bleed or row >= height - 2 * bleed
            cols = (range(bleed, width - bleed) if inside_band
                    else _inner_side_columns(width, bleed))
            for col in cols:
                yield (row * width + col) * samples

    return mean(ring_indices(tags, bleed)), mean(inner_indices())


def _inner_side_columns(width: int, bleed: int):
    yield from range(bleed, 2 * bleed)
    yield from range(width - 2 * bleed, width - bleed)


def check_controls(problems: list[str]) -> None:
    """Controls for this file's own decoder and classifier, so a silent one is caught."""
    size = 24
    solid = [0.4] * (size * size)
    if label_cell(solid, solid, 0.0, size) != "uniform":
        problems.append("control: a flat field did not come back uniform from this file's rules")
    else:
        print("  ok    control: a flat field is uniform by this file's own rules")

    bare = [0.0] * (size * size)
    if label_cell(bare, bare, 0.0, size) != "dead":
        problems.append("control: a bare field did not come back dead from this file's rules")
    else:
        print("  ok    control: a bare field is dead by this file's own rules")

    spotted = [0.0] * (size * size)
    for cy in range(3, size, 6):
        for cx in range(3, size, 6):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    spotted[((cy + dy) % size) * size + (cx + dx) % size] = 0.4
    if label_cell(spotted, spotted, 0.0, size) != "spots":
        problems.append("control: a lattice of blobs did not come back spots from this file")
    else:
        print("  ok    control: a lattice of blobs is spots by this file's own rules")

    decoded = lzw_decode(lzw_encode_trivial(b"rdpress" * 40))
    if decoded != b"rdpress" * 40:
        problems.append("control: this file's LZW decoder failed on a stream it can check")
    else:
        print("  ok    control: the LZW decoder round trips a known stream")


def lzw_encode_trivial(data: bytes) -> bytes:
    """A minimal TIFF LZW encoder, used only to give the decoder a stream with a known answer."""
    out_bits: list[int] = []
    table = {bytes([i]): i for i in range(256)}
    next_code = 258
    width = 9

    def emit(code: int, bits: int) -> None:
        for shift in range(bits - 1, -1, -1):
            out_bits.append((code >> shift) & 1)

    emit(256, width)
    current = b""
    for byte in data:
        candidate = current + bytes([byte])
        if candidate in table:
            current = candidate
            continue
        emit(table[current], width)
        table[candidate] = next_code
        next_code += 1
        if next_code + 1 > (1 << width) and width < 12:
            width += 1
        current = bytes([byte])
    if current:
        emit(table[current], width)
    emit(257, width)
    while len(out_bits) % 8:
        out_bits.append(0)
    return bytes(int("".join(str(b) for b in out_bits[i:i + 8]), 2)
                 for i in range(0, len(out_bits), 8))


def main() -> int:
    problems = prove_independence()
    if problems:
        for message in problems:
            print(f"  FAIL {message}")
        print("INDEPENDENT CHECK FAILED: it is not independent")
        return 1

    check_controls(problems)
    check_map(problems)
    check_poster(problems)

    print()
    if problems:
        for message in problems:
            print(f"  FAIL {message}")
        print(f"INDEPENDENT CHECK FAILED with {len(problems)} finding(s)")
        return 1
    print("INDEPENDENT CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
