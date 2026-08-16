#!/usr/bin/env bash
# The verify command. Its exit code is the result.
#
# Nothing here reports success for a step it did not run. A missing dependency is a FAILURE and not
# a skip: numpy, Pillow, a monospaced TrueType font and a CMYK ICC profile are all load bearing,
# and a suite that quietly steps over a missing profile reports the same green as one that proofed
# the file through it.
#
# Nothing here reads a rendered poster off the disk either. The print files are not committed. The
# cached quantised field is, and this script reruns one simulation from its parameters and requires
# that field back exactly, then renders the print files and measures what came out.
#
# The tree is digested before and after. A verify run that edits the repository can pass on a later
# run for reasons an earlier run created, which is indistinguishable from working.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

STEP=0
FAILED=0

step() {
  STEP=$((STEP + 1))
  printf '\n== %d. %s\n' "$STEP" "$1"
}

check() {
  if [ "$1" -eq 0 ]; then
    printf '   PASS\n'
  else
    printf '   FAIL (exit %d)\n' "$1"
    FAILED=$((FAILED + 1))
  fi
}

digest_tree() {
  "$PY" - <<'EOF'
import hashlib, os, subprocess
out = subprocess.run(["git", "ls-files"], capture_output=True, text=True)
digest = hashlib.sha256()
for name in sorted(out.stdout.split()):
    if os.path.exists(name):
        with open(name, "rb") as handle:
            digest.update(name.encode())
            digest.update(handle.read())
print(digest.hexdigest())
EOF
}

# ---------------------------------------------------------------- interpreter and dependencies

step "python"
PY="$(command -v python3 || true)"
if [ -z "$PY" ]; then
  printf '   FAIL no python3 on PATH. Install python 3.10 or newer; nothing below can run.\n'
  exit 1
fi
"$PY" - <<'EOF'
import sys
assert sys.version_info >= (3, 10), f"python 3.10+ required, found {sys.version.split()[0]}"
print(f"   python {sys.version.split()[0]}")
EOF
check $?
if [ "$FAILED" -ne 0 ]; then
  printf '\nVERIFY FAILED: the interpreter is too old, so nothing below could be run honestly.\n'
  exit 1
fi
export PYTHONPATH="$ROOT"
export PYTHONDONTWRITEBYTECODE=1

step "the four things this pipeline cannot work without"
"$PY" - <<'EOF'
import sys

problems = []
try:
    import numpy
    print(f"   numpy {numpy.__version__}")
except ImportError:
    problems.append("no numpy. pip install -r requirements.txt. The integrator, the classifier "
                    "and every measurement below need it")
try:
    import PIL
    print(f"   pillow {PIL.__version__}")
except ImportError:
    problems.append("no Pillow. pip install -r requirements.txt. Nothing can be composed, "
                    "written or soft proofed without it")
if not problems:
    from rdpress.art import find_font
    from rdpress.press import find_profile
    for label, finder in (("font", find_font), ("icc profile", find_profile)):
        try:
            print(f"   {label}: {finder()}")
        except FileNotFoundError as exc:
            problems.append(str(exc))
for message in problems:
    print(f"   FAIL {message}")
sys.exit(1 if problems else 0)
EOF
check $?
if [ "$FAILED" -ne 0 ]; then
  printf '\nVERIFY FAILED: a dependency is missing, so the rest of the suite could not be run.\n'
  printf 'That is "could not verify", not "verified". Install it and run this again.\n'
  exit 1
fi

BEFORE="$(digest_tree)"

# ---------------------------------------------------------------- the checks

step "unit tests"
timeout 900 "$PY" -m unittest discover -s tests -t . 2>&1 | tail -4
check "${PIPESTATUS[0]}"

step "the measurement is deterministic"
A="$(timeout 600 "$PY" scripts/measure.py | grep '^FINGERPRINT')"
B="$(timeout 600 "$PY" scripts/measure.py | grep '^FINGERPRINT')"
if [ -n "$A" ] && [ "$A" = "$B" ]; then
  printf '   %s\n' "$A"
  check 0
else
  printf '   two runs disagreed:\n     %s\n     %s\n' "$A" "$B"
  check 1
fi

step "sabotage suite, three gates and a null control"
# Every FAIL line, plus the tally. `tail -3` was here and it hid three of five failures behind
# the last two: the suite reported them correctly and this step threw them away, so the log said
# two problems where there were five. A summariser that can drop a failure is not a summariser.
SABOTAGE_LOG="$(mktemp)"
timeout 3600 "$PY" scripts/sabotage.py > "$SABOTAGE_LOG" 2>&1
SABOTAGE_EXIT=$?
grep -E "^ *(FAIL|[0-9]+ of [0-9]+|SABOTAGE SUITE)" "$SABOTAGE_LOG" || tail -3 "$SABOTAGE_LOG"
rm -f "$SABOTAGE_LOG"
check "$SABOTAGE_EXIT"

step "independent recomputation, a second reader that imports nothing from the package"
timeout 1800 "$PY" scripts/check_independent.py 2>&1 | tail -8
check "${PIPESTATUS[0]}"

step "privacy scan with planted controls"
timeout 300 "$PY" scripts/privacy_scan.py
check $?

step "the published page is not stale"
timeout 900 "$PY" scripts/build_docs.py --check
check $?

step "one cached poster field is regenerated from its parameters, not read"
timeout 900 "$PY" - <<'EOF'
import sys, time
from rdpress import posters as poster_line

manifest = {entry["name"]: entry for entry in poster_line.load("data/posters.json")["posters"]}
name, feed, kill, seed, ramp = poster_line.PLAN[0]
started = time.time()
rebuilt = poster_line.build_entry(name, feed, kill, seed, ramp)
recorded = manifest[name]

problems = []
for key in ("field_sha256", "label", "settled", "components", "rows", "cols"):
    if rebuilt[key] != recorded[key]:
        problems.append(f"{key}: rebuilt {rebuilt[key]!r}, the manifest says {recorded[key]!r}")
if not problems:
    print(f"   {name}: {rebuilt['steps']:,} steps rerun in {time.time() - started:.0f}s, field "
          f"sha256 {rebuilt['field_sha256'][:16]} as recorded, {rebuilt['label']}, "
          f"{rebuilt['components']} features")
for message in problems:
    print(f"   FAIL {message}")
sys.exit(1 if problems else 0)
EOF
check $?

step "the print files are written and measured, and the printer's checks pass"
timeout 1800 "$PY" - <<'EOF'
import os, subprocess, sys, tempfile

out_dir = tempfile.mkdtemp(prefix="rdpress-verify-")
run = subprocess.run([sys.executable, "-m", "rdpress", "posters", "--out", out_dir],
                     capture_output=True, text=True, timeout=1500,
                     env={**os.environ, "PYTHONPATH": os.getcwd()})
print("   " + "\n   ".join(line.strip() for line in run.stdout.strip().splitlines()))
if run.returncode != 0:
    print(f"   FAIL the poster command exited {run.returncode}: {run.stderr.strip()[:300]}")
    sys.exit(1)

from rdpress import posters as poster_line
from rdpress.press import check
from rdpress.spec import parse_size

problems = []
written = sorted(f for f in os.listdir(out_dir) if f.endswith(".tif"))
entries = poster_line.load("data/posters.json")["posters"]
if len(written) != len(entries):
    problems.append(f"{len(written)} files written for {len(entries)} posters: {written}")
for entry in entries:
    path = os.path.join(out_dir, f"{entry['name']}.tif")
    sheet = parse_size(entry["size"], entry["dpi"])
    _, _, focal = poster_line.render(entry)
    report = check(path, sheet, focal)
    for message in report["problems"]:
        problems.append(f"{entry['name']}: {message}")
    if report["max_tac"] <= 0:
        problems.append(f"{entry['name']}: the sheet carries no ink at all")
    print(f"   {entry['name']:10s} {report['size'][0]}x{report['size'][1]} px, {report['mode']}, "
          f"{report['dpi'][0]:.0f} dpi, {report['profile_bytes']} byte profile, peak "
          f"{report['max_tac']}% ink, bleed {report['bleed_ink']}% against trim edge "
          f"{report['trim_edge_ink']}%, {os.path.getsize(path) // 1024} KB")
for message in problems:
    print(f"   FAIL {message}")
sys.exit(1 if problems else 0)
EOF
check $?

step "the poster parameters still sit where the regime map says, one poster per regime"
timeout 300 "$PY" - <<'EOF'
import sys
from rdpress import posters as poster_line
from rdpress import sweep as sweep_mod

cells = {(round(c["feed"], 6), round(c["kill"], 6)): c
         for c in sweep_mod.load("data/sweep.json")["cells"]}
manifest = {entry["name"]: entry for entry in poster_line.load("data/posters.json")["posters"]}
patterned = {"spots", "stripes", "maze", "mitosis", "chaos"}

problems = []
seen = []
for name, feed, kill, seed, ramp in poster_line.PLAN:
    cell = cells.get((round(feed, 6), round(kill, 6)))
    if cell is None:
        problems.append(f"{name}: F{feed} k{kill} is not a cell in the map, so the map does not "
                        f"say anything about it")
        continue
    seen.append(cell["label"])
    if cell["label"] not in patterned:
        problems.append(f"{name}: the map calls F{feed} k{kill} {cell['label']}, which is not a "
                        f"pattern worth printing")
    poster = manifest[name]["label"]
    agreement = "agrees" if poster == cell["label"] else f"differs, the poster is {poster}"
    print(f"   {name:10s} map {cell['label']:8s} {agreement} (the poster runs a larger grid for "
          f"{manifest[name]['steps']:,} steps)")
if len(set(seen)) != len(seen):
    problems.append(f"the five posters do not cover five different regimes: {seen}")
for message in problems:
    print(f"   FAIL {message}")
sys.exit(1 if problems else 0)
EOF
check $?

step "bad input is refused by a message that names the problem"
timeout 300 "$PY" - <<'EOF'
import os, subprocess, sys

cases = [
    (["check", "no-such-file.tif", "--size", "11x14"], "no-such-file.tif"),
    (["check", "no-such-file.tif", "--size", "11x14", "--dpi", "26"], "26 dpi"),
    (["check", "no-such-file.tif", "--size", "eleven"], "as a trim size"),
    (["classify", "--feed", "9", "--kill", "0.062"], "feed"),
    (["map", "--sweep", "no-such-map.json"], "no-such-map.json"),
]
problems = []
for argv, wanted in cases:
    run = subprocess.run([sys.executable, "-m", "rdpress", *argv], capture_output=True, text=True,
                         timeout=120, env={**os.environ, "PYTHONPATH": os.getcwd()})
    combined = run.stdout + run.stderr
    if run.returncode == 0:
        problems.append(f"{' '.join(argv)}: exited 0")
    elif wanted not in combined:
        problems.append(f"{' '.join(argv)}: the message never mentions {wanted!r}: "
                        f"{combined.strip()[:160]}")
    else:
        print(f"   {' '.join(argv)} -> exit {run.returncode}, names {wanted!r}")
for message in problems:
    print(f"   FAIL {message}")
sys.exit(1 if problems else 0)
EOF
check $?

step "the README carries this script's own result"
"$PY" - <<'EOF'
import re, subprocess, sys

text = open("README.md", encoding="utf-8").read()
outside = re.sub(r"```.*?```", "", text, flags=re.S)
problems = []
if "## Status" not in text:
    problems.append("no Status section")
if "## Unfinished" not in text:
    problems.append("no Unfinished section")
if "VERIFY PASSED: rdpress" not in text:
    problems.append("the Status section does not carry this script's success line")
for marker in ("TODO", "NOT YET VERIFIED", "FIXME"):
    if marker in outside:
        problems.append(f"{marker} left outside a code block")
claimed = re.search(r"Ran (\d+) tests", text)
if not claimed:
    problems.append("the pasted transcript does not show a test count")
else:
    out = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                         capture_output=True, text=True, timeout=900)
    actual = re.search(r"Ran (\d+) tests", out.stderr)
    if not actual:
        problems.append("could not count the tests")
    elif actual.group(1) != claimed.group(1):
        problems.append(f"the README claims {claimed.group(1)} tests, there are {actual.group(1)}")
    else:
        print(f"   Status and Unfinished present, {actual.group(1)} tests as claimed")
for message in problems:
    print(f"   {message}")
sys.exit(1 if problems else 0)
EOF
check $?

# ---------------------------------------------------------------- the tree must be unchanged

step "verify did not modify the tree it was verifying"
AFTER="$(digest_tree)"
if [ "$BEFORE" = "$AFTER" ]; then
  printf '   %s tracked files unchanged\n' "$(git ls-files | wc -l)"
  check 0
else
  printf '   the tree changed during verification\n     before %s\n     after  %s\n' \
    "$BEFORE" "$AFTER"
  check 1
fi

# ---------------------------------------------------------------- result

printf '\n'
if [ "$FAILED" -eq 0 ]; then
  printf 'VERIFY PASSED: rdpress, %d of %d steps\n' "$STEP" "$STEP"
  exit 0
fi
printf 'VERIFY FAILED: %d of %d steps failed\n' "$FAILED" "$STEP"
exit 1
