#!/usr/bin/env python3
"""Independent ordinary-Collatz checks for the sparse-binary table.

The exhaustive part covers binary weights 0 through 5.  Weights 6 through 9
are witness checks only; this script deliberately does not present them as an
independent exhaustive proof of maximality.
"""

from __future__ import annotations


EXPECTED_MAXIMA = (3, 11, 83, 207, 316, 595)
WITNESSES = (
    (0, (), 3, 2),
    (1, (0,), 11, 7),
    (2, (0, 5), 83, 51),
    (3, (0, 5, 32), 207, 127),
    (4, (0, 5, 34, 99), 316, 194),
    (5, (0, 5, 38, 46, 97), 595, 365),
    (6, (0, 5, 38, 46, 97, 338), 900, 552),
    (7, (0, 5, 38, 46, 97, 338, 439), 1034, 634),
    (8, (0, 5, 38, 46, 97, 338, 529, 591), 1334, 818),
    (9, (0, 5, 38, 46, 97, 338, 500, 508, 517), 1647, 1010),
)


def first_drop(start: int, limit: int = 10_000) -> tuple[int, int, int]:
    value = start
    odd_steps = 0
    halvings = 0
    first_coefficient_crossing: int | None = None
    for step in range(1, limit + 1):
        if value & 1:
            value = 3 * value + 1
            odd_steps += 1
        else:
            value //= 2
            halvings += 1
        if first_coefficient_crossing is None and 3**odd_steps < 2**halvings:
            first_coefficient_crossing = step
        if value < start:
            if first_coefficient_crossing != step:
                raise AssertionError(
                    (start, step, first_coefficient_crossing, odd_steps, halvings)
                )
            return step, halvings, odd_steps
    raise AssertionError(("unresolved", start, limit))


def exhaustive_first_six_weights() -> tuple[int, ...]:
    longest = [0] * len(EXPECTED_MAXIMA)

    def visit(start: int, next_start_bit: int, weight: int) -> None:
        steps, halvings, _ = first_drop(start)
        longest[weight] = max(longest[weight], steps)
        if weight + 1 == len(longest):
            return
        # Adding a start-value bit at position >= halvings cannot alter the
        # certified descent.  Positions below it are the only children that
        # must be explored.
        for bit in range(next_start_bit, halvings):
            visit(start + (1 << bit), bit + 1, weight + 1)

    visit(5, 1, 0)
    return tuple(longest)


def main() -> None:
    maxima = exhaustive_first_six_weights()
    if maxima != EXPECTED_MAXIMA:
        raise AssertionError((maxima, EXPECTED_MAXIMA))

    for weight, q_bits, expected_steps, expected_halvings in WITNESSES:
        if len(q_bits) != weight or tuple(sorted(set(q_bits))) != q_bits:
            raise AssertionError((weight, q_bits))
        start = 5 + 2 * sum(1 << bit for bit in q_bits)
        steps, halvings, _ = first_drop(start)
        if (steps, halvings) != (expected_steps, expected_halvings):
            raise AssertionError(
                (weight, start, steps, halvings, expected_steps, expected_halvings)
            )

    print("PASS sparse weights: exhaustive maxima h=0..5; witnesses h=0..9")


if __name__ == "__main__":
    main()
