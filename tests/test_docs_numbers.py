"""
Documentation contract: every number in the README and the slide outline must be
traceable to an executed run in `results/*.json`.

This is the automated version of the project rule "no number in the docs that the
pipeline did not produce". `scripts/audit_numbers.py` implements the check; this test
runs it inside the normal suite (and therefore in CI).
"""

import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from audit_numbers import audit  # noqa: E402  (path set above)


def test_documented_numbers_are_traceable_to_results():
    if not os.path.isdir(os.path.join(ROOT, "results")):
        pytest.skip("results/ not present")
    problems = audit(ROOT)
    assert not problems, "numbers without a results source: " + ", ".join(
        f"{doc}:{token}" for doc, token in problems
    )
