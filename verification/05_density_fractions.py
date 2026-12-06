#!/usr/bin/env python3
"""Exact dynamic-programming and rational checks for density claims."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction


def removal_fraction(score: int) -> Fraction:
    first_three = sum(
        (
            Fraction(1, 2 ** (a + ((score + 2 * a + 2) // 3) - 1))
            for a in range(1, 4)
        ),
        Fraction(),
    )
    return first_three * Fraction(32, 31)


def main() -> None:
    survivors: Counter[int] = Counter({0: 1})
    expected_counts = {8: 26, 12: 247, 16: 2_970}
    for length in range(1, 17):
        next_survivors: Counter[int] = Counter()
        for score, count in survivors.items():
            for change in (2, -3):
                if score + change > 0:
                    next_survivors[score + change] += count
        survivors = next_survivors
        if length in expected_counts:
            observed = sum(survivors.values())
            if observed != expected_counts[length]:
                raise AssertionError((length, observed, expected_counts[length]))

    g = tuple(removal_fraction(score) for score in range(3))
    if g != (Fraction(22, 31), Fraction(21, 31), Fraction(13, 31)):
        raise AssertionError(g)
    for score in range(12):
        if removal_fraction(score + 3) != removal_fraction(score) / 2:
            raise AssertionError(score)

    second = Fraction()
    for v in range(3):
        second += Fraction(4, 31 * 2**v) * removal_fraction(2 * v + 1)
        second += Fraction(1, 62 * 2**v) * removal_fraction(2 * v + 2)
    second *= Fraction(32, 31)
    if second != Fraction(3_914, 29_791):
        raise AssertionError(second)

    if not Fraction(3_125, 3_456) < 1:
        raise AssertionError("density base must be below one")
    print("PASS density counts and exact removal fractions")


if __name__ == "__main__":
    main()
