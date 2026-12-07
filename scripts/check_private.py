"""Pre-commit guard: block anything that looks like private data before it reaches git.

Checks every staged file for:
  1. data-file extensions (csv, xlsx, parquet, pickle, joblib, db, ...)
  2. tax-id-like numbers (11 digits, with or without dashes)
  3. words from a private list kept OUTSIDE the repo, in .git/forbidden-words.txt
     (one word per line). It is not versioned on purpose: the list itself would reveal
     what it protects. Each clone needs its own copy; without it the check warns.

Usage: pre-commit runs it with the staged file names. Exit code 1 blocks the commit.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

DATA_EXT = {".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".feather", ".pkl", ".pickle",
            ".joblib", ".db", ".sqlite", ".env"}
TAX_ID = re.compile(r"\b\d{2}-?\d{8}-?\d\b")
SELF = Path(__file__).name


def forbidden_words() -> list[str]:
    git_dir = subprocess.run(["git", "rev-parse", "--git-dir"], capture_output=True, text=True).stdout.strip()
    f = Path(git_dir or ".git") / "forbidden-words.txt"
    if not f.exists():
        print(f"warning: {f} not found — private-word check skipped", file=sys.stderr)
        return []
    return [w.strip().lower() for w in f.read_text(encoding="utf-8").splitlines()
            if w.strip() and not w.startswith("#")]


def main(paths: list[str]) -> int:
    words, problems = forbidden_words(), []
    for p in map(Path, paths):
        if p.suffix.lower() in DATA_EXT or p.name.startswith(".env"):
            problems.append(f"{p}: data or secrets file type")
            continue
        if p.name == SELF or not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        low = text.lower()
        for n, line in enumerate(text.splitlines(), 1):
            if TAX_ID.search(line):
                problems.append(f"{p}:{n}: looks like a tax id")
        for w in words:
            # whole words only ("nico" must not match "unicode"); a trailing "." or "_" is literal
            if re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", low):
                problems.append(f"{p}: contains a private word (#{words.index(w) + 1} in forbidden-words.txt)")
    for x in problems:
        print(x, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
