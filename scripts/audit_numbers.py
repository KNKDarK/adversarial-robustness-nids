#!/usr/bin/env python
"""
Provenance audit: every decimal number in the README / slide outline must exist in
`results/*.json`.

The README and the slide deck are the two documents that quote experimental values, so
each number in them must be traceable to an executed run. The audit collects every
`digit.digit` token from the documents and checks it against the set of numbers present
in `results/seed_*.json`, `results/summary.json` and the preserved pre-fix baseline
`results/legacy_pre_fix_results.json` (both in raw and in percent form).

`IMPROVEMENT_REPORT.md` is excluded on purpose: it is a changelog that quotes superseded
values ("before" column) inside prose tables.

Usage:
    python scripts/audit_numbers.py            # exit 0 when clean
    python scripts/audit_numbers.py --verbose  # list every unmatched token
"""

import argparse
import glob
import json
import os
import re
import sys

DOCUMENTS = ("README.md", "presentation_slide_deck_outline.md")

# Tokens that are not experimental values (language/library versions, protocol names).
ALLOWED = {
    "3.11",   # Python version
    "1.26",   # NumPy pin (numpy==1.26.4, also covered by 4-dp token)
}

NUMBER_RE = re.compile(r"\d+\.\d+")
HEADING_RE = re.compile(r"^\s*#{1,6}\s")
CODE_FENCE_RE = re.compile(r"^\s*```")


def _result_numbers(results_dir: str) -> set:
    values = set()

    def add(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        for digits in (0, 1, 2, 3, 4):
            values.add(f"{value:.{digits}f}")
        # documents express probabilities as percentages
        for digits in (0, 1, 2):
            values.add(f"{value * 100:.{digits}f}")

    def walk(node):
        if isinstance(node, dict):
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)
        else:
            add(node)

    paths = sorted(glob.glob(os.path.join(results_dir, "seed_*.json")))
    paths.append(os.path.join(results_dir, "summary.json"))
    paths.append(os.path.join(results_dir, "legacy_pre_fix_results.json"))
    for path in paths:
        if os.path.exists(path):
            with open(path) as f:
                walk(json.load(f))
    return values


def _document_tokens(path: str) -> set:
    tokens = set()
    in_code = False
    with open(path) as f:
        for line in f:
            if CODE_FENCE_RE.match(line):
                in_code = not in_code
                continue
            if in_code or HEADING_RE.match(line):
                continue
            tokens.update(NUMBER_RE.findall(line))
    return tokens


def audit(root: str = ".") -> list:
    known = _result_numbers(os.path.join(root, "results"))
    problems = []
    for name in DOCUMENTS:
        path = os.path.join(root, name)
        if not os.path.exists(path):
            continue
        for token in sorted(_document_tokens(path)):
            if token in known or token in ALLOWED:
                continue
            problems.append((name, token))
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    problems = audit(args.root)
    if not problems:
        print(f"number audit: OK ({', '.join(DOCUMENTS)} traceable to results/*.json)")
        return 0
    for name, token in problems:
        print(f"number audit: {name}: {token} is not present in results/*.json")
    return 1


if __name__ == "__main__":
    sys.exit(main())
