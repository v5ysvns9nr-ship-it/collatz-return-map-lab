#!/usr/bin/env python3
"""Exact rational audit of the large equality-theta Farey certificate."""

from __future__ import annotations

from fractions import Fraction


P = 7_642_478_218_237_921_282_628_905_493_783_477_244_608_131_728_474_828_625_950_305_482_218_450_510_086_855
Q = 80_351_636_132_658_097_790_042_147_122_035_665_863_853_583_878_998_163_318_554_713_735_205_653_676_743_636
R = 8_694_387_867_030_261_903_563_167_341_187_032_121_655_161_447_564_567_809_771_609_202_643_492_270_495_031
S = 91_411_224_257_160_753_039_242_612_330_441_279_605_963_542_145_410_662_985_514_871_600_487_102_262_690_333
DPLUS_20 = 1_245_931_926_363_473_674_457_777_187_856_078_813_009_153_398_326_144_242_829_717_264_819_009_065_153_875_369_186_691_675_582_503_082_481_031_205_133_574_246_403_477_314_128_836_903_396_209_612_722_627_866_109_158


def log_bounds(value: int, terms: int = 320) -> tuple[Fraction, Fraction]:
    z = Fraction(value - 1, value + 1)
    z2 = z * z
    term = z
    partial = Fraction()
    for index in range(terms):
        partial += term / (2 * index + 1)
        term *= z2
    lower = 2 * partial
    tail = 2 * term / ((2 * terms + 1) * (1 - z2))
    return lower, lower + tail


def main() -> None:
    if R * Q - P * S != 1 or not Q < S:
        raise AssertionError("fractions are not ordered Farey neighbours")
    log2_lower, log2_upper = log_bounds(2)
    log3_lower, log3_upper = log_bounds(3)
    lower_delta = (27 * Q + P) * log2_lower - (17 * Q + P) * log3_upper
    upper_delta = (27 * S + R) * log2_upper - (17 * S + R) * log3_lower
    if lower_delta <= 0 or upper_delta >= 0:
        raise AssertionError((lower_delta, upper_delta))

    beta = Fraction(252_469, 2**27)
    ceiling = Fraction(3, 2) * beta * S * (1 + lower_delta) / lower_delta
    if not 2**524 < ceiling < 2**525:
        raise AssertionError(("ceiling size", ceiling))
    if ceiling >= DPLUS_20:
        raise AssertionError("the certified ceiling reaches the 20-block floor")

    print("PASS exact equality-theta Farey bracket and crossing barrier")


if __name__ == "__main__":
    main()
