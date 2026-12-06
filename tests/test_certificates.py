"""Fast public regression certificates for the Collatz return-map project."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import collatz_return_map_analysis as analysis  # noqa: E402


class ReturnMapCertificates(unittest.TestCase):
    def test_first_return_formula_on_small_range(self) -> None:
        analysis.verify_formula(2_000)

    def test_endpoint_counterexample_certificates(self) -> None:
        analysis.verify_equality_b_endpoint_monotonicity_failure()

    def test_zero_predecessor_nesting(self) -> None:
        analysis.verify_equality_b_zero_predecessor_nesting()

    def test_small_endpoint_descent_scan(self) -> None:
        self.assertIsNone(
            analysis.equality_b_endpoint_descent_counterexample(8)
        )


if __name__ == "__main__":
    unittest.main()
