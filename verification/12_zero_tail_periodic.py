#!/usr/bin/env python3
"""Independent zero-tail normal-form and fixed-period audit."""

from __future__ import annotations

from fractions import Fraction


OUTPUT_BASE = 71_283_491
BOUNDARY = {
    "A": (74_086_233, 27, 17),
    "B": (49_390_822, 28, 18),
}
COORDINATE_MODULUS = 15_232_695
OFFSETS = {"A": 8_408_226, "B": 2_802_742}
INCREMENT = 252_469
POSTRETURN_MINIMUM = 1_974_904_453_725_187


def transition(current: str, following: str) -> tuple[int, int, int, int]:
    output_power = BOUNDARY[current][2]
    next_base, next_power, _ = BOUNDARY[following]
    modulus = 2**next_power
    multiplier = 3**output_power
    residue = (
        (next_base - OUTPUT_BASE) * pow(multiplier, -1, modulus)
    ) % modulus
    numerator = OUTPUT_BASE + multiplier * residue - next_base
    if numerator % modulus:
        raise AssertionError((current, following, numerator))
    return residue, next_power, numerator // modulus, multiplier


def run_affine(run: int) -> tuple[int, int, int]:
    return (
        2 ** (28 + 27 * run),
        3 ** (18 + 17 * run),
        INCREMENT * 2 ** (27 * run),
    )


def word_affine(word: tuple[int, ...]) -> tuple[int, int, int]:
    modulus = 1
    multiplier = 1
    constant = 0
    for run in word:
        branch_modulus, branch_multiplier, branch_constant = run_affine(run)
        constant = branch_multiplier * constant + branch_constant * modulus
        multiplier *= branch_multiplier
        modulus *= branch_modulus
    return modulus, multiplier, constant


def inverse_closed(
    word: tuple[int, ...], endpoint: int, repetitions: int
) -> Fraction:
    modulus, multiplier, constant = word_affine(word)
    fixed = Fraction(-constant, multiplier - modulus)
    return fixed + Fraction(modulus, multiplier) ** repetitions * (
        endpoint - fixed
    )


def main() -> None:
    if OFFSETS["A"] != 3 * OFFSETS["B"]:
        raise AssertionError(OFFSETS)
    for current in "AB":
        for following in "AB":
            residue, power, base_output, multiplier = transition(current, following)
            additive = INCREMENT if following == "B" else 0
            numerator = (
                multiplier * (COORDINATE_MODULUS * residue + OFFSETS[current])
                + additive
            )
            denominator = 2**power
            expected = COORDINATE_MODULUS * base_output + OFFSETS[following]
            if numerator % denominator or numerator // denominator != expected:
                raise AssertionError((current, following, numerator, expected))

    saw_expanding = False
    saw_contracting = False
    for word in ((9,), (10,), (9, 9, 10), (9, 10, 10)):
        modulus, multiplier, constant = word_affine(word)
        fixed = Fraction(-constant, multiplier - modulus)
        direct = Fraction(POSTRETURN_MINIMUM)
        for repetitions in range(1, 6):
            direct = Fraction(modulus * direct - constant, multiplier)
            if direct != inverse_closed(word, POSTRETURN_MINIMUM, repetitions):
                raise AssertionError((word, repetitions, direct))
        if multiplier > modulus:
            saw_expanding = True
            if fixed >= 0:
                raise AssertionError((word, fixed))
            horizon = 1
            while inverse_closed(word, POSTRETURN_MINIMUM, horizon) > 0:
                horizon *= 2
                if horizon > 1 << 16:
                    raise AssertionError((word, horizon))
        else:
            saw_contracting = True
            if fixed <= 0 or not Fraction(multiplier, modulus) < 1:
                raise AssertionError((word, fixed))
    if not saw_expanding or not saw_contracting:
        raise AssertionError((saw_expanding, saw_contracting))

    print("PASS zero-tail normal form and both fixed-period cases")


if __name__ == "__main__":
    main()
