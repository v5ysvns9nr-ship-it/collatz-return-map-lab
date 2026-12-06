#!/usr/bin/env python3
"""High-precision numerical audit of the theta-section constants.

This is intentionally a numerical consistency check.  It is not a proof of
the analytic counting inequality from which the constants were derived.
"""

from __future__ import annotations

from decimal import Decimal, getcontext


def main() -> None:
    getcontext().prec = 100
    one = Decimal(1)
    two = Decimal(2)
    three = Decimal(3)
    theta = (two / three) * (one + three.sqrt()).ln() / two.ln()
    c_value = two ** (one + theta) * (three ** (two / three) + one)
    a_value = c_value * two**theta / (one - two ** (theta - one))
    c_zero = c_value ** (-one / theta) * (-a_value / three).exp()

    expected = {
        "theta": Decimal(
            "0.9666562089843305659474417067082527710904898560822545950210275"
        ),
        "C": Decimal(
            "12.03885117873927347134194015568818566362276930459201751933988"
        ),
        "A": Decimal(
            "1029.784138920024268707834950441790651712154909012297588301529"
        ),
        "c0": Decimal(
            "6.391727912824202922474730407779652579513945229554216951892169e-151"
        ),
    }
    observed = {"theta": theta, "C": c_value, "A": a_value, "c0": c_zero}
    tolerances = {
        "theta": Decimal("1e-60"),
        "C": Decimal("1e-58"),
        "A": Decimal("1e-56"),
        "c0": Decimal("1e-208"),
    }
    for name, value in observed.items():
        if abs(value - expected[name]) > tolerances[name]:
            raise AssertionError((name, value, expected[name]))

    print(
        "PASS numerical theta audit:",
        f"C={c_value:.15f}",
        f"A={a_value:.15f}",
        f"c0={c_zero:.15E}",
    )


if __name__ == "__main__":
    main()
