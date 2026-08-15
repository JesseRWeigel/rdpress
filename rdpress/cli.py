"""Command line. Every subcommand either measures something or writes a file it can rebuild."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import posters as poster_line
from . import sweep as sweep_mod
from .classify import (CHAOS_STAT_DRIFT, DEAD_VMAX, LABELS, MITOSIS_COUNT_DRIFT,
                       SPOT_CIRCULARITY, STRIPE_ANISOTROPY, UNIFORM_CONTRAST, classify)
from .gs import NOISE, SETTLED_REL_RESIDUAL, Params, simulate
from .ink import RAMPS
from .press import check as press_check
from .spec import parse_size

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEEP_PATH = os.path.join(ROOT, "data", "sweep.json")
POSTER_PATH = os.path.join(ROOT, "data", "posters.json")

GLYPHS = {"dead": ".", "uniform": "-", "spots": "o", "stripes": "=", "maze": "%",
          "mitosis": "*", "chaos": "#", "unstable": "!"}


def cmd_ramps(args) -> int:
    for name in sorted(RAMPS):
        ramp = RAMPS[name]
        print(f"{name:12s} peak {ramp.peak_tac:5.1f}% ink   {ramp.note}")
        print("             " + " ".join(f"{ink.name}" for _, ink in ramp.stops))
    return 0


def cmd_thresholds(args) -> int:
    print("the decision procedure, in order, with the constant each clause reads")
    print(f"  dead      v_max        <  {DEAD_VMAX}")
    print(f"  uniform   contrast     <  {UNIFORM_CONTRAST}")
    print(f"  mitosis   not settled and circularity >= {SPOT_CIRCULARITY} "
          f"and count_drift > {MITOSIS_COUNT_DRIFT}")
    print(f"  chaos     not settled and stat_drift  >  {CHAOS_STAT_DRIFT}")
    print(f"  spots     circularity  >= {SPOT_CIRCULARITY}")
    print(f"  stripes   anisotropy   >= {STRIPE_ANISOTROPY}")
    print("  maze      everything else that is patterned")
    print(f"  settled   rel_residual <  {SETTLED_REL_RESIDUAL}")
    return 0


def cmd_classify(args) -> int:
    args.noise = NOISE if args.noise is None else args.noise
    run = simulate(Params(args.feed, args.kill), size=args.size, steps=args.steps,
                   seed=args.seed, window=args.window, noise=args.noise)
    metrics = classify(run)
    print(json.dumps(metrics.as_dict(), indent=1, sort_keys=True))
    return 0


def cmd_sweep(args) -> int:
    spec = sweep_mod.SweepSpec(n_feed=args.n, n_kill=args.n, size=args.size,
                               steps=args.steps, window=args.window, seed=args.seed)
    started = time.time()

    def progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  {done}/{total} cells, {time.time() - started:.0f}s", file=sys.stderr)

    data = sweep_mod.run_sweep(spec, workers=args.workers, progress=progress)
    sweep_mod.save(data, args.out)
    print(f"{len(data['cells'])} cells to {args.out}")
    for label, count in sorted(data["counts"].items(), key=lambda kv: -kv[1]):
        if count:
            print(f"  {label:9s} {count:4d}  {100 * count / len(data['cells']):5.1f}%")
    return 0


def render_map(data: dict) -> list[str]:
    """The regime map as text, kill across, feed down."""
    spec = data["spec"]
    kills = sweep_mod._axis(spec["kill_lo"], spec["kill_hi"], spec["n_kill"])
    feeds = sweep_mod._axis(spec["feed_lo"], spec["feed_hi"], spec["n_feed"])
    grid = {(c["i"], c["j"]): c["label"] for c in data["cells"]}
    lines = [f"kill {kills[0]:.4f} to {kills[-1]:.4f} across, "
             f"feed {feeds[0]:.4f} to {feeds[-1]:.4f} down"]
    for i, feed in enumerate(feeds):
        row = "".join(GLYPHS.get(grid.get((i, j), "unstable"), "?") for j in range(len(kills)))
        lines.append(f"  {feed:.4f} {row}")
    lines.append("  key      " + "  ".join(f"{GLYPHS[label]} {label}" for label in LABELS
                                           if label != "unstable"))
    return lines


def cmd_map(args) -> int:
    data = sweep_mod.load(args.sweep)
    print("\n".join(render_map(data)))
    total = len(data["cells"])
    print()
    for label, count in sorted(data["counts"].items(), key=lambda kv: -kv[1]):
        if count:
            print(f"  {label:9s} {count:4d}  {100 * count / total:5.1f}%")
    return 0


def cmd_fields(args) -> int:
    """Regenerate the cached poster fields. Slow, and only needed when the plan changes."""
    entries = []
    for name, feed, kill, seed, ramp in poster_line.PLAN:
        started = time.time()
        entry = poster_line.build_entry(name, feed, kill, seed, ramp)
        entries.append(entry)
        print(f"  {name:10s} {entry['label']:8s} settled={entry['settled']} "
              f"rel={entry['rel_residual']:.2e} {time.time() - started:.0f}s", file=sys.stderr)
    poster_line.save({"posters": entries}, args.out)
    print(f"{len(entries)} fields to {args.out}")
    return 0


def cmd_posters(args) -> int:
    data = poster_line.load(args.manifest)
    problems = 0
    for entry in data["posters"]:
        if args.only and entry["name"] != args.only:
            continue
        report = poster_line.write_poster(entry, args.out)
        state = "settled" if entry["settled"] else "NOT SETTLED"
        print(f"  {entry['name']:10s} {entry['label']:8s} {state:11s} "
              f"peak {report['max_tac']}% ink, {len(report['problems'])} problem(s), "
              f"{report['bytes'] if 'bytes' in report else ''}")
        for message in report["problems"]:
            print(f"      {message}")
            problems += 1
    return 1 if problems else 0


def cmd_check(args) -> int:
    sheet = parse_size(args.size, args.dpi)
    focal = tuple(int(v) for v in args.focal.split(",")) if args.focal else sheet.safe_box
    report = press_check(args.file, sheet, focal)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 1 if report["problems"] else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rdpress", description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)

    subs.add_parser("ramps", help="the ink ramps and their peak coverage").set_defaults(
        func=cmd_ramps)
    subs.add_parser("thresholds", help="the classifier decision procedure").set_defaults(
        func=cmd_thresholds)

    one = subs.add_parser("classify", help="run one parameter pair and classify it")
    one.add_argument("--feed", type=float, required=True)
    one.add_argument("--kill", type=float, required=True)
    one.add_argument("--size", type=int, default=sweep_mod.DEFAULT_SIZE)
    one.add_argument("--steps", type=int, default=sweep_mod.DEFAULT_STEPS)
    one.add_argument("--window", type=int, default=sweep_mod.DEFAULT_WINDOW)
    one.add_argument("--seed", type=int, default=0)
    one.add_argument("--noise", type=float, default=None,
                     help="initial noise amplitude; 0 starts from the bare square, which is what "
                          "scripts/check_independent.py reintegrates against")
    one.set_defaults(func=cmd_classify)

    sw = subs.add_parser("sweep", help="sweep the plane and write the regime map")
    sw.add_argument("--n", type=int, default=sweep_mod.DEFAULT_STEPS_PER_AXIS)
    sw.add_argument("--size", type=int, default=sweep_mod.DEFAULT_SIZE)
    sw.add_argument("--steps", type=int, default=sweep_mod.DEFAULT_STEPS)
    sw.add_argument("--window", type=int, default=sweep_mod.DEFAULT_WINDOW)
    sw.add_argument("--seed", type=int, default=0)
    sw.add_argument("--workers", type=int, default=None)
    sw.add_argument("--out", default=SWEEP_PATH)
    sw.set_defaults(func=cmd_sweep)

    mp = subs.add_parser("map", help="print the regime map that was already computed")
    mp.add_argument("--sweep", default=SWEEP_PATH)
    mp.set_defaults(func=cmd_map)

    fl = subs.add_parser("fields", help="regenerate the cached poster fields, slow")
    fl.add_argument("--out", default=POSTER_PATH)
    fl.set_defaults(func=cmd_fields)

    ps = subs.add_parser("posters", help="render the print files from the cached fields")
    ps.add_argument("--manifest", default=POSTER_PATH)
    ps.add_argument("--out", required=True)
    ps.add_argument("--only", default=None)
    ps.set_defaults(func=cmd_posters)

    ck = subs.add_parser("check", help="measure any print file, not only ours")
    ck.add_argument("file")
    ck.add_argument("--size", required=True)
    ck.add_argument("--dpi", type=int, default=300)
    ck.add_argument("--focal", default=None)
    ck.set_defaults(func=cmd_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
