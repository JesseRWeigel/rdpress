#!/usr/bin/env python3
"""Generate docs/index.html from the data, so the page cannot drift from what was measured.

`--check` rebuilds it and diffs against what is on disk, which is what `scripts/verify.sh` runs.
A published page that quietly went stale is a page making claims nothing is checking.
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rdpress import posters as poster_line  # noqa: E402
from rdpress import sweep as sweep_mod  # noqa: E402
from rdpress.classify import (CHAOS_STAT_DRIFT, DEAD_VMAX, MITOSIS_COUNT_DRIFT,  # noqa: E402
                              SPOT_CIRCULARITY, STRIPE_ANISOTROPY, UNIFORM_CONTRAST)
from rdpress.gs import DT, DU, DV, SETTLED_REL_RESIDUAL  # noqa: E402
from rdpress.ink import RAMPS  # noqa: E402
from rdpress.press import find_profile, ink_percent, soft_proof  # noqa: E402
from rdpress.spec import BLEED_IN, MAX_TAC, SAFE_IN, parse_size  # noqa: E402

OUT = os.path.join(ROOT, "docs", "index.html")
SWEEP = os.path.join(ROOT, "data", "sweep.json")
POSTERS = os.path.join(ROOT, "data", "posters.json")

# Preview resolution. The same composition code at a lower dpi, so the preview is the poster
# itself rather than a separate drawing that could disagree with it. 72 is the floor the print
# spec accepts, and it refuses anything below: a preview composed at a resolution the press would
# reject is a preview of something that could not be printed, which is the opposite of a proof.
# The proof is then reduced by an integer factor with BOX, an average, so the page carries a
# sensible number of bytes without the reduction inventing anything.
PREVIEW_DPI = 72
PREVIEW_REDUCE = 2

COLOURS = {
    "dead": "#1b1d20", "uniform": "#3b4046", "spots": "#e0653a", "stripes": "#f0b429",
    "maze": "#3f9d6b", "mitosis": "#7a5cc6", "chaos": "#d0417e", "unstable": "#ff0000",
}

STYLE = """
:root { color-scheme: light dark; --bg:#faf9f7; --fg:#191a1c; --muted:#5e636b; --line:#e2e3e6;
        --card:#fff; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#141517; --fg:#eceae6; --muted:#959aa2; --line:#282a2e; --card:#1c1e21; }
}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);
  font:16px/1.6 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:60rem;margin:0 auto;padding:3rem 1.25rem 4rem}
h1{font-size:clamp(1.9rem,5vw,2.7rem);margin:0 0 .3rem;letter-spacing:-.03em}
h2{font-size:1.15rem;margin:2.8rem 0 .8rem;padding-bottom:.35rem;border-bottom:1px solid var(--line)}
p{color:var(--muted);max-width:46rem}
.lede{color:var(--fg);font-size:1.06rem}
.wrap{overflow-x:auto;-webkit-overflow-scrolling:touch}
svg{display:block;max-width:100%;height:auto}
table{width:100%;border-collapse:collapse;font-size:.88rem;min-width:34rem}
th,td{text-align:left;padding:.4rem .6rem;border-bottom:1px solid var(--line);
  vertical-align:top}
th{color:var(--muted);font-weight:600} td.num{font-variant-numeric:tabular-nums;text-align:right}
.key{display:flex;flex-wrap:wrap;gap:.5rem 1rem;margin:.8rem 0;font-size:.85rem;color:var(--muted)}
.key span{display:inline-flex;align-items:center;gap:.4rem}
.key i{width:.85rem;height:.85rem;border-radius:2px;display:inline-block}
.grid{display:grid;gap:1.1rem;grid-template-columns:repeat(auto-fill,minmax(12rem,1fr));
  margin-top:1rem}
.grid figure{margin:0}
.grid img{width:100%;height:auto;display:block;border:1px solid var(--line);border-radius:3px}
.grid figcaption{font-size:.78rem;color:var(--muted);margin-top:.4rem;line-height:1.4}
.grid b{color:var(--fg);font-size:.85rem}
.warn{color:#d0417e;font-weight:600}
code{background:var(--card);border:1px solid var(--line);border-radius:3px;padding:.08rem .3rem;
  font-size:.85em}
pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.9rem;
  overflow-x:auto;font-size:.82rem}
footer{margin-top:3rem;color:var(--muted);font-size:.85rem}
"""


def escape(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def map_svg(data: dict) -> str:
    """The regime map as a grid of cells. Generated from the same JSON the tests read."""
    spec = data["spec"]
    feeds = sweep_mod._axis(spec["feed_lo"], spec["feed_hi"], spec["n_feed"])
    kills = sweep_mod._axis(spec["kill_lo"], spec["kill_hi"], spec["n_kill"])
    cell = 22
    pad_left, pad_bottom, pad_top = 62, 44, 18
    width = pad_left + cell * len(kills) + 14
    height = pad_top + cell * len(feeds) + pad_bottom

    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
             f'role="img" aria-label="Gray-Scott regime map over feed and kill">']
    for record in data["cells"]:
        x = pad_left + record["j"] * cell
        y = pad_top + record["i"] * cell
        colour = COLOURS.get(record["label"], "#f00")
        title = (f"feed {record['feed']:.6f}, kill {record['kill']:.6f}: {record['label']}"
                 f"{'' if record['settled'] else ', not settled'}")
        parts.append(f'<rect x="{x}" y="{y}" width="{cell - 1}" height="{cell - 1}" '
                     f'fill="{colour}"><title>{escape(title)}</title></rect>')
    for index in range(0, len(feeds), 3):
        y = pad_top + index * cell + cell * 0.68
        parts.append(f'<text x="{pad_left - 8}" y="{y}" font-size="11" text-anchor="end" '
                     f'fill="currentColor" opacity=".65">{feeds[index]:.4f}</text>')
    for index in range(0, len(kills), 3):
        x = pad_left + index * cell + cell * 0.5
        y = pad_top + len(feeds) * cell + 14
        parts.append(f'<text x="{x}" y="{y}" font-size="11" text-anchor="middle" '
                     f'fill="currentColor" opacity=".65" '
                     f'transform="rotate(38 {x} {y})">{kills[index]:.4f}</text>')
    parts.append(f'<text x="{pad_left}" y="{pad_top - 5}" font-size="11" fill="currentColor" '
                 f'opacity=".65">kill rate across, feed rate down</text>')
    parts.append("</svg>")
    return "".join(parts)


def preview(entry: dict) -> str:
    """A soft proof of the poster, composed by the same code at a lower resolution."""
    small = dict(entry)
    small["dpi"] = PREVIEW_DPI
    sheet, image, _ = poster_line.render(small)
    proof = soft_proof(image, find_profile())
    width, height = proof.size
    proof = proof.resize((width // PREVIEW_REDUCE, height // PREVIEW_REDUCE), Image.BOX)
    buffer = io.BytesIO()
    proof.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def poster_row(entry: dict) -> tuple[str, dict]:
    sheet = parse_size(entry["size"], entry["dpi"])
    _, image, focal = poster_line.render(dict(entry, dpi=PREVIEW_DPI))
    peak = int(ink_percent(image).max())
    state = ("settled" if entry["settled"]
             else f'<span class="warn">not settled</span>')
    figure = (
        f'<figure><img src="{preview(entry)}" alt="{escape(entry["name"])}, '
        f'{escape(entry["label"])}" loading="lazy">'
        f'<figcaption><b>{escape(entry["name"])}</b><br>'
        f'{escape(entry["label"])}, {state}<br>'
        f'F {entry["feed"]:.6f}, k {entry["kill"]:.6f}<br>'
        f'{escape(entry["ramp"])}, {sheet.describe()}</figcaption></figure>'
    )
    return figure, {"peak": peak, "focal": focal}


def build() -> str:
    sweep_data = sweep_mod.load(SWEEP)
    poster_data = poster_line.load(POSTERS)
    spec = sweep_data["spec"]
    total = len(sweep_data["cells"])
    counts = {k: v for k, v in sweep_data["counts"].items() if v}
    patterned = [c for c in sweep_data["cells"]
                 if c["label"] in ("spots", "stripes", "maze", "mitosis", "chaos")]
    settled = [c for c in patterned if c["settled"]]
    dull = counts.get("dead", 0) + counts.get("uniform", 0)

    key = "".join(
        f'<span><i style="background:{COLOURS[label]}"></i>{label} '
        f'{counts.get(label, 0)}</span>'
        for label in ("dead", "uniform", "spots", "stripes", "maze", "mitosis", "chaos")
    )

    rows = "".join(
        f'<tr><td>{label}</td><td class="num">{count}</td>'
        f'<td class="num">{100 * count / total:.1f}%</td></tr>'
        for label, count in sorted(counts.items(), key=lambda kv: -kv[1])
    )

    figures = []
    peaks = []
    for entry in poster_data["posters"]:
        figure, measured = poster_row(entry)
        figures.append(figure)
        peaks.append(measured["peak"])

    poster_rows = "".join(
        f'<tr><td>{escape(e["name"])}</td><td>{escape(e["label"])}</td>'
        f'<td>{"yes" if e["settled"] else "<b>no</b>"}</td>'
        f'<td class="num">{e["feed"]:.6f}</td><td class="num">{e["kill"]:.6f}</td>'
        f'<td class="num">{e["seed"]}</td>'
        f'<td class="num">{e["rel_residual"]:.2e}</td>'
        f'<td class="num">{e["components"]}</td>'
        f'<td><code>{e["field_sha256"][:12]}</code></td></tr>'
        for e in poster_data["posters"]
    )

    ramp_rows = "".join(
        f'<tr><td>{name}</td><td class="num">{RAMPS[name].peak_tac:.0f}%</td>'
        f'<td>{escape(RAMPS[name].note)}</td></tr>'
        for name in sorted(RAMPS)
    )

    sample = poster_data["posters"][0]
    sample_sheet = parse_size(sample["size"], sample["dpi"])

    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rdpress</title>
<meta name="description" content="Where the interesting Gray-Scott regimes actually sit, and a
print ready poster series drawn from them.">
<style>{STYLE}</style>
<main>
<h1>rdpress</h1>
<p class="lede">The Gray-Scott feed and kill plane, swept at {spec['n_feed']} by {spec['n_kill']}
points, every cell classified by measurement rather than by eye. <b>{dull} of {total} cells
({100 * dull / total:.0f}%) are a dead field or a flat one.</b> The patterned part is
{len(patterned)} cells in a narrow crescent, and only <b>{len(settled)} of those
{len(patterned)}</b> had stopped moving after {spec['steps']:,} steps. All
{len(settled)} of them are spots.</p>

<h2>The regime map</h2>
<p>Each square is one simulation at {spec['size']}&times;{spec['size']}, run for
{spec['steps']:,} steps of the same integrator with the same seed, then classified. Hover a square
for its rates. The dull half of the picture is the finding: the interesting regimes sit on a thin
arc, and almost everything to the left of it settles to a uniform field.</p>
<div class="wrap">{map_svg(sweep_data)}</div>
<div class="key">{key}</div>
<div class="wrap"><table>
<tr><th>regime</th><th>cells</th><th>share</th></tr>{rows}
</table></div>

<h2>How each label is earned</h2>
<p>An ordered decision procedure over measured quantities. The first clause that matches wins, and
the order is part of the definition.</p>
<div class="wrap"><table>
<tr><th>label</th><th>the test</th></tr>
<tr><td>dead</td><td>peak V below {DEAD_VMAX}</td></tr>
<tr><td>uniform</td><td>peak to trough spread of V below {UNIFORM_CONTRAST}</td></tr>
<tr><td>mitosis</td><td>not settled, circularity at or above {SPOT_CIRCULARITY},
  component count drifting by more than {MITOSIS_COUNT_DRIFT} across the last window</td></tr>
<tr><td>chaos</td><td>not settled, coverage drift plus count drift above
  {CHAOS_STAT_DRIFT}</td></tr>
<tr><td>spots</td><td>area weighted circularity 4&pi;A/P&sup2; at or above
  {SPOT_CIRCULARITY} on the minority phase</td></tr>
<tr><td>stripes</td><td>orientation order parameter at or above {STRIPE_ANISOTROPY} in the
  Fourier annulus around the dominant wavelength</td></tr>
<tr><td>maze</td><td>everything else that is patterned</td></tr>
<tr><td>settled</td><td>RMS change across one window, over the pattern amplitude, below
  {SETTLED_REL_RESIDUAL}</td></tr>
</table></div>
<p>The classifier is checked against controls: a bare field must come back dead, a lattice of
discs must come back spots, a sine grating must come back stripes, an inverted spot field must
still come back spots. Without those a classifier can be perfectly self consistent and still be
labelling noise.</p>

<h2>The posters</h2>
<p>Five sheets, one per regime, at {sample['size']} inches and {sample['dpi']} dpi:
{sample_sheet.describe()}. Two of them come from regimes that never settle, and they say so on
their own caption plates, because a snapshot of a moving pattern is a different image at a
different step count. Previews below are soft proofs of the CMYK file through the press profile
and back, composed by the same code at {PREVIEW_DPI} dpi, the lowest resolution the print spec
accepts, then reduced {PREVIEW_REDUCE}&times; with a box filter for this page.</p>
<div class="grid">{"".join(figures)}</div>
<div class="wrap"><table>
<tr><th>name</th><th>regime</th><th>settled</th><th>feed</th><th>kill</th><th>seed</th>
<th>residual</th><th>features</th><th>field digest</th></tr>{poster_rows}
</table></div>

<h2>Print specification</h2>
<p>Reused from <a href="https://github.com/JesseRWeigel/pressline">pressline</a>, which learned
these at the press rather than from a manual.</p>
<div class="wrap"><table>
<tr><th>rule</th><th>why</th></tr>
<tr><td>bleed {BLEED_IN} in, rounded up to {sample_sheet.bleed_px} px</td>
<td>an eighth of an inch at {sample['dpi']} dpi is not a whole number of pixels, and extra bleed
is trimmed away while missing bleed prints as a white hairline</td></tr>
<tr><td>trim exact or refused</td><td>the trim is the size on the label, and a fractional pixel
there makes the cut guesswork</td></tr>
<tr><td>safe area {SAFE_IN} in</td><td>the caption plate stays inside it, because the cut
wanders</td></tr>
<tr><td>total ink under {MAX_TAC}%</td><td>past that the sheet cannot dry and it offsets onto the
next one. Peak measured across the five posters: {max(peaks)}%</td></tr>
<tr><td>box resampling, never Lanczos</td><td>Lanczos has negative lobes, so it is not an average
and can return a value outside the range of its inputs. Measured in the tests</td></tr>
<tr><td>CMYK with an embedded profile</td><td>ink values are uninterpretable without one</td></tr>
</table></div>
<div class="wrap"><table>
<tr><th>ramp</th><th>peak ink</th><th>note</th></tr>{ramp_rows}
</table></div>

<h2>Reproducing it</h2>
<pre>git clone https://github.com/JesseRWeigel/rdpress &amp;&amp; cd rdpress
pip install -r requirements.txt
bash scripts/verify.sh

python3 -m rdpress map                      # the regime map above, as text
python3 -m rdpress sweep --n 9              # a coarser sweep of your own
python3 -m rdpress classify --feed 0.031667 --kill 0.063750
python3 -m rdpress posters --out out        # the print files, from the cached fields</pre>
<p>The full print files are not committed. What is committed is the quantised simulation field for
each poster, a few tens of kilobytes of base64, plus the parameters and digests that rebuild the
rest. Verification regenerates rather than reads.</p>

<footer>Gray-Scott with du={DU}, dv={DV}, dt={DT} on a periodic grid.
Catalog task ART-018. Nothing here has been printed on paper.</footer>
</main>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="rebuild and diff against docs/index.html rather than writing it")
    args = parser.parse_args()

    page = build()
    if args.check:
        if not os.path.exists(OUT):
            print(f"  FAIL {os.path.relpath(OUT, ROOT)} does not exist. Run this without --check.")
            return 1
        with open(OUT, encoding="utf-8") as handle:
            existing = handle.read()
        if existing != page:
            print(f"  FAIL {os.path.relpath(OUT, ROOT)} is stale: it is {len(existing)} bytes and "
                  f"the data now generates {len(page)}. Rebuild it.")
            return 1
        print(f"  docs/index.html matches the data ({len(page) // 1024} KB)")
        return 0

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        handle.write(page)
    print(f"wrote {os.path.relpath(OUT, ROOT)} ({len(page) // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
