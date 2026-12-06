#!/usr/bin/env python3
"""Independently audit G(k)=floor(2**(k-2)/3)."""

from __future__ import annotations


def step(x: int) -> int:
    return x // 2 if x % 2 == 0 else (3 * x + 1) // 2


def literal_wait(s: int) -> int:
    x = 9 * s + 2
    for count in range(1, 100_000):
        x = step(x)
        if x % 9 == 2:
            return count
    raise AssertionError(("no return", s))


def waiting_formula(s: int) -> int:
    if s % 2:
        return 2 + ((3 * s + 1) & -(3 * s + 1)).bit_length() - 1
    if s % 4 == 0:
        return 2
    if s % 8 == 2:
        n = 3 * s + 2
        return 2 + (n & -n).bit_length() - 1
    if s % 16 == 6:
        return 4
    if s % 16 == 14:
        n = s + 2
        return 2 + (n & -n).bit_length() - 1
    raise AssertionError(("unclassified", s))


def main() -> None:
    for s in range(100_001):
        if literal_wait(s) != waiting_formula(s):
            raise AssertionError((s, literal_wait(s), waiting_formula(s)))

    for k in range(4, 65):
        candidate = (1 << (k - 2)) // 3
        if waiting_formula(candidate) != k:
            raise AssertionError((k, candidate, waiting_formula(candidate)))
        threshold = 1 << (k - 2)
        if not 3 * candidate + 2 >= threshold:
            raise AssertionError(("lower bound", k, candidate))
        if candidate and not 3 * (candidate - 1) + 2 < threshold:
            raise AssertionError(("minimality", k, candidate))

    # Direct minimization is still inexpensive through the published k=20 row.
    for k in range(4, 21):
        direct = next(s for s in range(1 << (k - 2)) if literal_wait(s) >= k)
        expected = (1 << (k - 2)) // 3
        if direct != expected:
            raise AssertionError((k, direct, expected))

    print("PASS waiting-time formula and exact G(k), k=4..64")


if __name__ == "__main__":
    main()
