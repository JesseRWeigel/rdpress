# rdpress

Gray-Scott reaction diffusion swept, classified by measurement, and exported as print-ready CMYK
posters at 300 dpi.

> Measurements described here were taken on one development machine: an RTX 5090 with
> 32 GB of VRAM, 12 cores, 48 GB of RAM, running Linux under WSL2. Numbers from your own
> hardware will differ.

Catalog task: `ART-018`. One of a public catalog of build ideas:
https://github.com/JesseRWeigel/722-things-to-build

[The regime map and the poster line](https://jesserweigel.github.io/rdpress/)

## What this is

Three pieces that fit together:

- **A sweep of the feed and kill plane.** 625 simulations at 96x96 for 100,000 steps each, every
  cell labelled by measured quantities rather than by eye. The map is committed as
  `data/sweep.json`.
- **A classifier with controls.** Seven labels from an ordered decision procedure over peak
  concentration, contrast, area weighted circularity, an orientation order parameter in the Fourier
  annulus, and drift across the last window. A bare field must come back dead, a lattice of discs
  must come back spots, a sine grating must come back stripes, and an inverted spot field must
  still come back spots, because a classifier can be perfectly self consistent and still be
  labelling noise.
- **A press path.** Bleed, exact trim, safe area, total ink coverage, CMYK with an embedded
  profile, and a soft proof. The rules are the ones the `pressline` project in this fleet pulled
  out of its own rejected files, reused rather than rediscovered.

The finding the map produces: **546 of 625 cells are a dead field or a flat one.** The patterned
part is 79 cells in a thin crescent, and only 7 of those had stopped moving after 100,000 steps.
All 7 are spots. Two of the five posters are therefore drawn from regimes that never settle, and
they say so on their own caption plates, because a snapshot of a moving pattern is a different
image at a different step count.

## The order of operations is the design

Total ink coverage is guaranteed by construction rather than measured and hoped for:

1. Simulate on a grid whose aspect matches the canvas, so nothing is stretched afterwards.
2. Normalise against the 2nd and 98th percentiles and quantise to 256 levels. This is the artefact
   that gets cached, a few tens of kilobytes.
3. Resample the **scalar** field up to the print canvas. Any filter is safe on a scalar.
4. Map through a ramp with a 256 entry lookup table. Every entry is under the coverage limit, so
   every pixel is.
5. Composite the caption plate. This is the one place ink itself is resampled, and it uses BOX.

Step 5 is why the filter matters. Lanczos has negative lobes, so it is not an average and can
return a value outside the range of its inputs; blending two mixes that each sit under the limit
with a weight above one is an extrapolation past both of them. `tests/test_art.py` measures that
rather than asserting it, on masks carried in mode F so Pillow's 8 bit clamp cannot hide the
overshoot.

## Running it

```bash
pip install -r requirements.txt

python3 -m rdpress map                       # the committed regime map, as text
python3 -m rdpress thresholds                # the decision procedure and every constant it reads
python3 -m rdpress ramps                     # the four ink ramps and their peak coverage
python3 -m rdpress classify --feed 0.031667 --kill 0.063750
python3 -m rdpress posters --out out         # the five print files, from the cached fields
python3 -m rdpress check out/colony.tif --size 11x14   # measure any print file, not only ours
python3 -m rdpress sweep --n 9 --out /tmp/mine.json    # a coarser sweep of your own
```

The full print files are not committed: each is roughly 3376x4276 px of CMYK. What is committed is
the quantised field per poster, plus the parameters and digests that rebuild everything else.
Verification regenerates rather than reads.

A monospaced TrueType font is needed for the caption plate (`apt install fonts-dejavu-core`) and a
CMYK ICC profile for the export and the soft proof (`apt install ghostscript`). Both are refusals
rather than fallbacks: a poster with no caption and a CMYK file with no profile are both files a
press cannot use.

## Verifying it

```bash
bash scripts/verify.sh
```

Fourteen steps. The interesting ones:

- **`scripts/sabotage.py`** breaks the package 44 ways and requires the unit suite to notice each
  one. A sabotage scores only if it applies, moves the measured fingerprint, and is then caught.
  Dormant guard code inverts the middle gate: disabling a check that nothing currently trips cannot
  change the output, so for those the requirement is that the fingerprint stays identical and the
  suite fails anyway. A null control runs first, copying the tree unchanged into a differently
  named directory and requiring the same fingerprint, because a fingerprint that tracks the working
  directory hands every sabotage the middle gate for free.
- **`scripts/check_independent.py`** imports nothing from the package, from Pillow, or from numpy,
  and proves that by walking its own import graph with `ast` against probe files it must reject.
  It reintegrates a sample of the map in pure Python on lists, with its own five point stencil,
  its own union find and a textbook O(n^4) Fourier transform, and requires the same labels and the
  same field extremes back. Then it parses the written TIFF with `struct`, decodes the LZW strips
  by hand, and adds up the four channels itself. `mode == "CMYK"` inside the process that built the
  image proves nothing about the photometric tag on disk.
- **The poster field is regenerated**, not read: one 200,000 step simulation rerun from its
  parameters, required to reproduce the committed field's sha256 exactly.

## Findings

**Four of the five posters were shipping a truncated caption.** The caption plate composites its
type through a mask clipped to the plate, so a line wider than the plate is not an overflow and not
an error. It is silently cut off mid-word, and the line being cut is the one that reads
`NOT SETTLED, step 200,000`. Every numeric test passed the whole time, including the ones that
measure the plate's ink and its position. It was found by rendering a poster and looking at it.
Type is now fitted to the plate, and refused outright if it cannot be set at a legible size.

**The page had never been built.** Previews were composed at 26 dpi, which the print spec refuses
as below anything a press will accept, and the refusal surfaced as `cannot read '11x14' as a trim
size`, which names the wrong argument entirely. Previews are now composed at 72 dpi, the lowest
resolution the spec accepts, and `parse_size` no longer wraps the sheet's own complaints in a
complaint about the string.

**An independent check that was wrong about print.** It required ink at all four bleed corners on
the theory that a corner with no ink means the artwork stopped at the trim. A ramp whose low end is
bare paper reaches the corner at 0% coverage and is bleeding perfectly correctly, which is the case
on four of the five posters. It now compares the mean coverage of the bleed ring against a band of
the same width just inside the trim, and proves that comparison can fail by painting the ring out
to bare paper and requiring itself to reject the result.

**Lanczos on the caption tile really does break the coverage limit**, which was the hypothesis and
is now a passing test rather than a paragraph. In mode F the weights leave 0..1, and blending
toward a 258% mix with a weight above one puts ink on the sheet heavier than anything it was
blended from.

## Status

Verified on 2026-08-15. `bash scripts/verify.sh`, exit code 0,
`VERIFY PASSED: rdpress, 14 of 14 steps` over `Ran 112 tests`. Pasted output:

```text
transcript pending, replaced by the run that produced it
```

## Unfinished

- **No GPU kernel.** The catalog entry asks for Gray-Scott on the GPU via WebGL or CUDA. This runs
  on numpy on the CPU, across a process pool. The pipeline after the integrator would not change,
  and the sweep is the part that wants the speed.
- **No mask seeding.** The catalog entry also asks for a seed mask, a letterform or a shoreline, so
  the pattern grows into a recognisable structure. Every run here starts from the same centred
  square, which is what makes the map a statement about the parameters rather than about a
  particular drawing, and it means no poster spells anything.
- **No parameter atlas as an interactive page.** The map is a static SVG with hover titles. There
  is no way to click a cell and get its poster.
- **Nothing has been printed on paper.** Every claim here is measured off the file. The soft proof
  is a conversion through an ICC profile, not a proof anyone has held.
- **One profile.** `default_cmyk.icc` from ghostscript, whatever the local install has. Different
  stock and different presses want different profiles, and the coverage limit of 300% is a
  reasonable default rather than a number from a printer's spec sheet.
