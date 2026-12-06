#!/usr/bin/env python3
"""Exact shifted-affine and constant-shift minimax audit."""

from __future__ import annotations

from fractions import Fraction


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
OPTIMAL_SHIFT = Fraction(-6_598, 111_389)
OPTIMAL_ERROR = Fraction(14_336, 111_389)


def v2(n: int) -> int:
    return (n & -n).bit_length() - 1


def branches(max_steps: int) -> list[tuple[int, int, int, int, int, str]]:
    result = [
        (0, 2, 1, 0, 0, "s=0 mod 4"),
        (6, 4, 1, 1, 2, "s=6 mod 16"),
    ]
    for delta in (0, 2, 4):
        first_h = 0 if delta == 4 else 1
        for h in range(first_h, max_steps + 1):
            steps = delta + h + 2
            if steps > max_steps:
                break
            for e in (0, 1):
                w = TAIL_W[(delta, e, h % 2)]
                residue = (2 ** (delta + h) * w - 2**delta - 2) // 9
                odds = h + e
                output = (3**odds * w - 9) // 36
                result.append(
                    (residue, steps, odds, output, delta, f"delta={delta},h={h},e={e}")
                )
    return result


def shifted_error(
    steps: int, odds: int, delta: int, shift: Fraction
) -> Fraction:
    inverse_scale = Fraction(2**steps, 3**odds)
    input_offset = Fraction(2**delta + 2, 9)
    return (
        input_offset - shift + (shift - Fraction(1, 4)) * inverse_scale
    ) / steps


def main() -> None:
    active = {"delta=4,h=7,e=1", "delta=4,h=8,e=1"}
    seen: set[str] = set()
    for residue, steps, odds, output, delta, label in branches(32):
        scale = Fraction(3**odds, 2**steps)
        left = Fraction(output) + Fraction(1, 4)
        right = scale * (Fraction(residue) + Fraction(2**delta + 2, 9))
        if left != right:
            raise AssertionError((label, left, right))

        eta = {0: 1, 2: 5, 4: 21}[delta]
        x_value = 12 * residue + 3
        output_x = 12 * output + 3
        if v2(x_value + eta) != steps:
            raise AssertionError((label, x_value, eta, steps))
        if output_x * 2**steps != 3**odds * (x_value + eta):
            raise AssertionError((label, output_x, x_value, eta))

        error = shifted_error(steps, odds, delta, OPTIMAL_SHIFT)
        if error > OPTIMAL_ERROR:
            raise AssertionError((label, error, OPTIMAL_ERROR))
        if label in active:
            if error != OPTIMAL_ERROR:
                raise AssertionError((label, error, OPTIMAL_ERROR))
            seen.add(label)
    if seen != active:
        raise AssertionError((seen, active))

    print("PASS shifted affine identity and exact constant-shift optimum")


if __name__ == "__main__":
    main()
