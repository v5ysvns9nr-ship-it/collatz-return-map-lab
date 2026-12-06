#!/usr/bin/env python3
"""Literal-versus-closed-form audit of the marker first-return map."""

from __future__ import annotations


def v2(n: int) -> int:
    return (n & -n).bit_length() - 1


def step(x: int) -> int:
    return x // 2 if x % 2 == 0 else (3 * x + 1) // 2


def literal_return(s: int) -> tuple[int, int, int]:
    x = 9 * s + 2
    odd_steps = 0
    for count in range(1, 100_000):
        if x & 1:
            odd_steps += 1
        x = step(x)
        if x % 9 == 2:
            return (x - 2) // 9, count, odd_steps
    raise AssertionError(("no return", s))


def formula_return(s: int) -> tuple[int, int, int, int]:
    if s % 4 == 0:
        return 3 * (s // 4), 2, 1, 0
    if s % 16 == 6:
        return 3 * ((s - 6) // 16) + 1, 4, 1, 2

    if s % 2:
        delta = 0
    elif s % 8 == 2:
        delta = 2
    elif s % 16 == 14:
        delta = 4
    else:
        raise AssertionError(("unclassified", s))

    z = (9 * s + 2) // 2**delta
    h = v2(z + 1)
    d = 3**h * ((z + 1) // 2**h)
    e = ((d - 1) // 2) % 2
    next_s = (3**e * d - 9) // 36
    return next_s, delta + h + 2, h + e, delta


def main() -> None:
    for s in range(100_001):
        next_s, steps, odds, delta = formula_return(s)
        literal = literal_return(s)
        if literal != (next_s, steps, odds):
            raise AssertionError((s, literal, (next_s, steps, odds)))
        x = 12 * s + 3
        next_x = 12 * next_s + 3
        eta = {0: 1, 2: 5, 4: 21}[delta]
        if v2(x + eta) != steps:
            raise AssertionError((s, x, eta, steps))
        if next_x * 2**steps != 3**odds * (x + eta):
            raise AssertionError((s, next_x, steps, odds, x, eta))

    print("PASS first-return formula, literal iteration, and X recurrence")


if __name__ == "__main__":
    main()
