#!/usr/bin/env python3
"""Scan every tracked file for anything that should not be public, with controls that prove it read.

A scanner that opens no files is silent in exactly the same way as a clean tree, so this one plants
credential shaped strings where it must find them and fails unless it does. It also fails when
almost nothing is tracked, because before the first commit `git ls-files` returns nothing at all
and a scan over zero files passes without ever opening one.

Three specific traps this fleet has fallen into, all closed here:

  * **A NUL byte makes a file invisible.** git and grep classify a file containing a NUL as binary
    and skip it, and a scan that skips a file reports the same "ok" as a scan that read it. So this
    one refuses any tracked file containing a NUL rather than passing over it, and there are none:
    the cached poster fields are stored as base64 text precisely so that they can be read.
  * **The pattern list matches itself.** The patterns are assembled from fragments at runtime, so
    this file does not contain a complete instance of any of them.
  * **A case insensitive credential regex false positives on base64.** AWS key ids are uppercase by
    definition, so that pattern stays case sensitive.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Assembled, never written whole. A literal here would be found in this file on every run.
PATTERNS = [
    ("aws access key", re.compile("AKIA" + r"[0-9A-Z]{16}")),
    ("openai style key", re.compile("sk" + "-" + r"[A-Za-z0-9]{20,}")),
    ("github token", re.compile("gh" + "[pousr]" + "_" + r"[A-Za-z0-9]{30,}")),
    ("openrouter key", re.compile("sk" + "-or-" + "v1-" + r"[A-Za-z0-9]{32,}")),
    ("private key block", re.compile("-----BEGIN " + r"[A-Z ]*PRIVATE KEY-----")),
    ("bearer header", re.compile(r"[Aa]uthorization:\s*[Bb]earer\s+" + r"[A-Za-z0-9._\-]{16,}")),
    ("password assignment", re.compile(r"(?i)\b(password|passwd|secret)\s*[=:]\s*['\"][^'\"]{6,}")),
    ("home path", re.compile(r"/home/[a-z][a-z0-9_-]+/")),
]

# Controls. Each must be found, or the scanner is not reading what it claims to read.
CONTROLS = [
    ("aws access key", "api_key = " + "AKIA" + "1234567890ABCDEF"),
    ("github token", "token: " + "ghp" + "_" + "a" * 36),
    ("home path", "path = " + "/home/" + "somebody" + "/projects/thing"),
    ("private key block", "-----BEGIN " + "RSA " + "PRIVATE KEY-----"),
]

MINIMUM_TRACKED = 20


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                         check=False)
    return [line for line in out.stdout.splitlines() if line.strip()]


def scan_text(name: str, text: str) -> list[str]:
    findings = []
    for label, pattern in PATTERNS:
        for match in pattern.finditer(text):
            findings.append(f"{name}: {label}: {match.group(0)[:40]}")
    return findings


def scan_file(path: str, name: str) -> tuple[list[str], bool]:
    try:
        with open(path, "rb") as handle:
            blob = handle.read()
    except OSError as exc:
        return [f"{name}: could not be read: {exc}"], False
    if b"\x00" in blob:
        return [f"{name}: contains a NUL byte, so git and grep would treat it as binary and skip "
                f"it. Nothing in this repository needs one: write the escape rather than the "
                f"byte, or store the data as text"], False
    return scan_text(name, blob.decode("utf-8", errors="replace")), True


def main() -> int:
    files = tracked_files()
    if len(files) < MINIMUM_TRACKED:
        print(f"FAIL only {len(files)} tracked file(s), and a scan over nothing passes trivially. "
              f"Commit before scanning.")
        return 1

    problems: list[str] = []
    read = 0
    for name in files:
        findings, opened = scan_file(os.path.join(ROOT, name), name)
        read += 1 if opened else 0
        problems.extend(findings)

    with tempfile.TemporaryDirectory() as tmp:
        for label, body in CONTROLS:
            planted = os.path.join(tmp, "control.txt")
            with open(planted, "w", encoding="utf-8") as handle:
                handle.write(body + "\n")
            found, opened = scan_file(planted, "control.txt")
            if not opened or not any(label in message for message in found):
                print(f"FAIL the planted {label} control was not detected, so this scan proves "
                      f"nothing about the {read} files it just read")
                return 1

    if read != len(files):
        problems.append(f"only {read} of {len(files)} tracked files were actually opened")

    print(f"  read {read} of {len(files)} tracked files, {len(CONTROLS)} planted controls all "
          f"detected")
    if problems:
        for message in problems:
            print(f"  FAIL {message}")
        print(f"PRIVACY SCAN FAILED with {len(problems)} finding(s)")
        return 1
    print("PRIVACY SCAN PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
