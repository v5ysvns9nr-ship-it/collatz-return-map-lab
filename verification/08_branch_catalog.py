#!/usr/bin/env python3
"""Independent branch-residue and 34+6 catalog audit."""

from __future__ import annotations


TAIL_W = {
    (0, 0, 0): 21,
    (0, 0, 1): 15,
    (0, 1, 0): 3,
    (0, 1, 1): 33,
    (2, 0, 0): 33,
    (2, 0, 1): 3,
    (2, 1, 0): 15,
    (2, 1, 1): 21,
    (4, 0, 0): 9,
    (4, 0, 1): 27,
    (4, 1, 0): 27,
    (4, 1, 1): 9,
}


def step(x: int) -> int:
    return x // 2 if x % 2 == 0 else (3 * x + 1) // 2


def literal_return(s: int) -> tuple[int, int, int]:
    x = 9 * s + 2
    odd_steps = 0
    for count in range(1, 1_000):
        if x & 1:
            odd_steps += 1
        x = step(x)
        if x % 9 == 2:
            return (x - 2) // 9, count, odd_steps
    raise AssertionError(("no return", s))


def long_branch(delta: int, h: int, e: int) -> tuple[int, int, int, int]:
    w = TAIL_W[(delta, e, h % 2)]
    numerator = 2 ** (delta + h) * w - 2**delta - 2
    if numerator % 9:
        raise AssertionError((delta, h, e, w, numerator))
    residue = numerator // 9
    steps = delta + h + 2
    odd_steps = h + e
    output_numerator = 3**odd_steps * w - 9
    if output_numerator % 36:
        raise AssertionError((delta, h, e, w, output_numerator))
    return residue, steps, odd_steps, output_numerator // 36


def main() -> None:
    contracting_long = 0
    expansion_families = 0
    for delta in (0, 2, 4):
        first_h = 0 if delta == 4 else 1
        for e in (0, 1):
            first_expanding: int | None = None
            for h in range(first_h, 33):
                residue, steps, odds, output = long_branch(delta, h, e)
                if literal_return(residue) != (output, steps, odds):
                    raise AssertionError((delta, h, e, residue))
                if 3**odds < 2**steps:
                    if first_expanding is not None:
                        raise AssertionError(("re-entered contraction", delta, e, h))
                    contracting_long += 1
                elif first_expanding is None:
                    first_expanding = h
            if first_expanding is None:
                raise AssertionError(("missing expansion tail", delta, e))
            expansion_families += 1

    # The two finite special branches are s=0 mod 4 and s=6 mod 16.
    if literal_return(0) != (0, 2, 1):
        raise AssertionError(literal_return(0))
    if literal_return(6) != (1, 4, 1):
        raise AssertionError(literal_return(6))
    if contracting_long + 2 != 34 or expansion_families != 6:
        raise AssertionError((contracting_long, expansion_families))

    print("PASS branch catalog: 34 contraction branches + 6 symbolic tails")


if __name__ == "__main__":
    main()
