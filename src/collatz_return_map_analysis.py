#!/usr/bin/env python3
"""Audit and explore the Collatz first-return map on numbers 2 mod 9.

The marker 9*s + 2 is iterated by the accelerated Collatz map

    T(x) = x/2            (x even)
    T(x) = (3*x + 1)/2    (x odd).

This module implements the closed first-return formula F(s), checks it against
literal T iteration, and computes record first-descent times for F.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb, gcd, log
from random import Random


def v2(n: int) -> int:
    """Return the exponent of 2 in a positive integer n."""
    if n <= 0:
        raise ValueError("v2 is defined here only for positive integers")
    return (n & -n).bit_length() - 1


def v3(n: int) -> int:
    """Return the exponent of 3 in a nonzero integer n."""
    if n == 0:
        raise ValueError("v3 is defined here only for nonzero integers")
    n = abs(n)
    exponent = 0
    while n % 3 == 0:
        n //= 3
        exponent += 1
    return exponent


def collatz_step(x: int) -> int:
    """One accelerated Collatz step."""
    if x <= 0:
        raise ValueError("x must be positive")
    return x // 2 if x % 2 == 0 else (3 * x + 1) // 2


@dataclass(frozen=True)
class ReturnData:
    next_s: int
    steps: int
    odd_steps: int
    branch: str


@dataclass(frozen=True)
class PrefixData:
    marker_s: int
    total_steps: int
    total_odd_steps: int


@dataclass(frozen=True)
class Branch:
    residue: int
    steps: int
    odd_steps: int
    base_output: int
    label: str


@dataclass(frozen=True)
class BranchAffine:
    """Affine form of one return branch: F(s) = (P*s + c) / M."""

    modulus: int
    multiplier: int
    constant: int


@dataclass(frozen=True)
class WordAffine:
    """One admissible finite word of first-return branches."""

    start_residue: int
    modulus: int
    multiplier: int
    constant: int
    base_output: int


@dataclass(frozen=True)
class DriftState:
    """Exact real-drift coordinates for a finite return word.

    If X=12*s+3, then after the represented word

        X_current = (X_start + compensation) / inverse_scale.
    """

    inverse_scale: Fraction
    compensation: Fraction


@dataclass(frozen=True)
class MarkerScaleCrossing:
    """First marker-return endpoint at which the inverse scale exceeds one."""

    start_s: int
    endpoint_s: int
    returns: int
    total_steps: int
    total_odd_steps: int
    inverse_scale: Fraction
    compensation: Fraction


@dataclass(frozen=True)
class CylinderState:
    """A complete congruence cylinder after a fixed number of returns.

    Starts in this state have the form start_residue + 2**total_steps * z,
    with z_low <= z <= z_high.  Their current marker index is
    current_base + 3**total_odd_steps * z.
    """

    start_residue: int
    total_steps: int
    total_odd_steps: int
    current_base: int
    z_low: int
    z_high: int


# For a long branch, W is the unique integer in {1, 3, ..., 35} such that
#
#   2**(delta+h) * W == 2**delta + 2  (mod 9),
#   3**h * W          == 1 + 2*e       (mod 4).
#
# The key is (delta, e, h mod 2).  Splitting by the parity of h turns every
# infinite tail into a geometric subsequence.
TAIL_W: dict[tuple[int, int, int], int] = {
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


# Best constant shift for the uniform logarithmic drift estimate proved in the
# accompanying notes.  The two active constraints are the adjacent branches
# (delta,h,e)=(4,7,1) and (4,8,1).
OPTIMAL_SHIFT = Fraction(-6598, 111389)
OPTIMAL_SHIFT_ERROR = Fraction(14336, 111389)
MAX_CONTRACTION_FIXED_CEILING = Fraction(1_240_029, 6_487)
MAX_CONTRACTION_MODULUS = 2**16
FIRST_CROSSING_LIFT_GAP_FACTOR = 114_688
FIRST_CROSSING_STEP_GAP_NUMERATOR = 57_344
MAX_OFFSET_PER_STEP = Fraction(7, 2)
PARADOXICAL_VERIFIED_BOUND = 28_000_000_000_000_000_000
FIRST_CROSSING_Q_LOWER_BOUND = 10_439_860_591
FIRST_CROSSING_A_LOWER_BOUND = 6_586_818_670
AMORTIZED_POTENTIAL = Fraction(11_160_261, 1_896_721)
AMORTIZED_COMPENSATION_RATE = Fraction(2_711_472, 1_896_721)
MAX_FINAL_CROSSING_EXCESS = Fraction(32_223_291, 1_896_721)
COLLATZ_VERIFIED_LIMIT = 2**71
COUNTEREXAMPLE_CROSSING_Q_LOWER_BOUND = 20_249_582_285
COUNTEREXAMPLE_CROSSING_A_LOWER_BOUND = 12_776_063_961
PAIR_AMORTIZED_POTENTIAL = Fraction(-586_675_493_649, 269_592_161_779)
PAIR_AMORTIZED_COMPENSATION_RATE = Fraction(
    376_934_197_248, 269_592_161_779
)
PAIR_FINAL_CROSSING_EXCESS = Fraction(
    12_648_569_805_585, 269_592_161_779
)
PAIR_ODD_PREFIX_ALLOWANCE = Fraction(
    5_494_242_496_512, 269_592_161_779
)
COUNTEREXAMPLE_PAIR_RATE_BOUND = Fraction(1_399, 1_000)

# Exact boundary form of the two equality blocks A=CE and B=EE.  Requiring
# both the input and output to lie on the continuing q-boundary gives
#
#   A: q=R_A+2**27*z -> R+3**17*z,
#   B: q=R_B+2**28*z -> R+3**18*z.
EQUALITY_BOUNDARY_OUTPUT_BASE = 71_283_491
EQUALITY_BOUNDARY_DATA: dict[str, tuple[int, int, int]] = {
    "A": (74_086_233, 27, 17),
    "B": (49_390_822, 28, 18),
}

# Integer normal form for a zero-lift equality tail.  If z parametrizes the
# current A/B boundary input, put Y=D*z+k_X.  The four quotient transitions
# then collapse to
#
#   next A: Y' = 3**a_X * Y / 2**27,
#   next B: Y' = (3**a_X * Y + c) / 2**28.
EQUALITY_ZERO_COORDINATE_MODULUS = 15_232_695
EQUALITY_ZERO_COORDINATE_OFFSETS = {
    "A": 8_408_226,
    "B": 2_802_742,
}
EQUALITY_ZERO_COORDINATE_INCREMENT = 252_469

# Standard-step parity blocks behind the two equality-return letters.  Here
# 0 is an even Collatz step and 1 is an odd Collatz step.  A B-to-B run with
# r intervening A states contributes the parity block B*A**r.  Consequently
# the least-surplus r=9/10 word is the non-erasing morphic image
#
#   0 -> B*A**9,  1 -> B*A**10
#
# of its lower-mechanical 0/1 word.  The two images do not commute, which is
# the finite certificate needed when the standard quasi-Sturmian structure
# theorem is applied in the accompanying notes.
EQUALITY_RETURN_PARITY_C = "0000" + "1" * 7 + "01"
EQUALITY_RETURN_PARITY_E = "0000" + "1" * 8 + "01"
EQUALITY_PARITY_BLOCK_A = EQUALITY_RETURN_PARITY_C + EQUALITY_RETURN_PARITY_E
EQUALITY_PARITY_BLOCK_B = EQUALITY_RETURN_PARITY_E + EQUALITY_RETURN_PARITY_E

# Every B-coordinate reached after one complete B-return lies in one of two
# lifts of the same CRT class.  The smaller lift is attained by a run with no
# intervening A state; it is therefore the exact universal post-return floor.
EQUALITY_B_POSTRETURN_CRT_RESIDUE = 7_751_738_495_902
EQUALITY_B_POSTRETURN_CRT_MODULUS = 1_967_152_715_229_285
EQUALITY_B_POSTRETURN_MINIMUM = 1_974_904_453_725_187
EQUALITY_B_ODD_CORE_PERIOD = 9_565_938
EQUALITY_B_ODD_CORE_MINIMUM = 77
EQUALITY_B_ODD_CORE_MINIMUM_RUN = 5_775_001
EQUALITY_B_ZERO_RUN_ODD_CORE_MINIMUM = 616_772_479

# Exact one-sided minimum from the exhaustive 20-block equality scan.  It is
# reused below as a proved barrier for much longer first coefficient crossings.
EQUALITY_DPLUS_20_MINIMUM = (
    1_245_931_926_363_473_674_457_777_187_856_078_813_009_153_398_326_144_242_829_717_264_819_009_065_153_875_369_186_691_675_582_503_082_481_031_205_133_574_246_403_477_314_128_836_903_396_209_612_722_627_866_109_158
)

# A certified Farey-neighbour bracket for
#
#   theta = (27*log(2)-17*log(3)) / (log(3)-log(2)).
#
# The lower and upper fractions have determinant one.  Exact atanh-series
# bounds for log(2) and log(3), checked below, certify their orientation.
EQUALITY_THETA_LOWER_NUMERATOR = (
    7_642_478_218_237_921_282_628_905_493_783_477_244_608_131_728_474_828_625_950_305_482_218_450_510_086_855
)
EQUALITY_THETA_LOWER_DENOMINATOR = (
    80_351_636_132_658_097_790_042_147_122_035_665_863_853_583_878_998_163_318_554_713_735_205_653_676_743_636
)
EQUALITY_THETA_UPPER_NUMERATOR = (
    8_694_387_867_030_261_903_563_167_341_187_032_121_655_161_447_564_567_809_771_609_202_643_492_270_495_031
)
EQUALITY_THETA_UPPER_DENOMINATOR = (
    91_411_224_257_160_753_039_242_612_330_441_279_605_963_542_145_410_662_985_514_871_600_487_102_262_690_333
)


def long_branch_residue(delta: int, h: int, e: int) -> tuple[int, int]:
    """Return (r, g) for the long branch E^delta U^h E epsilon.

    Here epsilon is E for e=0 and U for e=1.  The branch consists of one
    residue r modulo 2**g, where g = delta + h + 2.
    """
    if delta not in (0, 2, 4):
        raise ValueError("delta must be 0, 2, or 4")
    if h < (0 if delta == 4 else 1):
        raise ValueError("h is too small for this delta family")
    if e not in (0, 1):
        raise ValueError("e must be 0 or 1")

    g = delta + h + 2
    modulus = 2**g
    # If z+1=2^h*w, then 3^h*w == 1+2e (mod 4).
    w_mod_4 = (pow(pow(3, h, 4), -1, 4) * (1 + 2 * e)) % 4
    r = (
        pow(9, -1, modulus)
        * (2 ** (delta + h) * w_mod_4 - 2 - 2**delta)
    ) % modulus
    return r, g


def long_branch_closed_data(
    delta: int, h: int, e: int
) -> tuple[int, int, int, int, int]:
    """Return the exact (W, r, g, a, v) data for a long branch.

    Here r is the least input residue modulo 2**g, a=h+e is the number of
    odd steps, and v=F(r).  Once h parity is fixed, W is constant and both r
    and v satisfy simple two-step recurrences.
    """
    if delta not in (0, 2, 4):
        raise ValueError("delta must be 0, 2, or 4")
    if h < (0 if delta == 4 else 1):
        raise ValueError("h is too small for this delta family")
    if e not in (0, 1):
        raise ValueError("e must be 0 or 1")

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
    base_output = output_numerator // 36
    return w, residue, steps, odd_steps, base_output


def branch_affine(branch: Branch) -> BranchAffine:
    """Return M, P, c for F(s)=(P*s+c)/M on one branch."""
    modulus = 2**branch.steps
    multiplier = 3**branch.odd_steps
    constant = modulus * branch.base_output - multiplier * branch.residue
    return BranchAffine(modulus, multiplier, constant)


def branch_offset_class(branch: Branch) -> int:
    """Return delta in {0,2,4} for the shifted first-return identity."""
    if branch.label == "s=0 mod 4":
        return 0
    if branch.label == "s=6 mod 16":
        return 2
    if branch.label.startswith("delta="):
        return int(branch.label.split(",", 1)[0].split("=", 1)[1])
    raise ValueError(f"unknown branch label: {branch.label}")


def branch_integer_offset(branch: Branch) -> int:
    """Return eta in {1,5,21} for X'=lambda*(X+eta), X=12*s+3."""
    return {0: 1, 2: 5, 4: 21}[branch_offset_class(branch)]


def extend_drift(state: DriftState, branch: Branch) -> DriftState:
    """Append one branch to the exact (H,J) drift recurrence."""
    inverse_branch_scale = Fraction(
        2**branch.steps, 3**branch.odd_steps
    )
    return DriftState(
        state.inverse_scale * inverse_branch_scale,
        state.compensation
        + branch_integer_offset(branch) * state.inverse_scale,
    )


def survival_ceiling(state: DriftState) -> Fraction | None:
    """Largest X_start allowed by this endpoint when net scale contracts.

    None means inverse_scale <= 1, so this endpoint is automatically at least
    the start because compensation is positive.
    """
    if state.inverse_scale <= 1:
        return None
    return state.compensation / (state.inverse_scale - 1)


def first_marker_scale_crossing(
    start_s: int, max_returns: int = 100_000
) -> MarkerScaleCrossing | None:
    """Return the first marker endpoint with H=2**Q/3**A > 1.

    The function samples the coefficient only at successive first returns to
    the residue class 2 mod 9.  It is therefore a marker-return analogue of a
    coefficient stopping time, not the ordinary step-by-step version.
    """
    if start_s < 1:
        raise ValueError("start_s must be positive")
    if max_returns < 1:
        raise ValueError("max_returns must be positive")

    current_s = start_s
    total_steps = 0
    total_odd_steps = 0
    state = DriftState(Fraction(1), Fraction(0))
    for return_count in range(1, max_returns + 1):
        data = first_return_formula(current_s)
        branch = Branch(
            0,
            data.steps,
            data.odd_steps,
            0,
            data.branch,
        )
        state = extend_drift(state, branch)
        total_steps += data.steps
        total_odd_steps += data.odd_steps
        current_s = data.next_s
        if state.inverse_scale > 1:
            return MarkerScaleCrossing(
                start_s,
                current_s,
                return_count,
                total_steps,
                total_odd_steps,
                state.inverse_scale,
                state.compensation,
            )
    return None


def verify_first_marker_crossing_bound(
    limit: int, max_returns: int = 100_000
) -> tuple[int, int, tuple[int, ...], tuple[MarkerScaleCrossing, ...]]:
    """Verify the exact first-crossing bound on all starts through ``limit``.

    If the first crossing is at marker return m, all preceding H-values are at
    most one.  Since eta is one of 1, 5, 21, this proves J_m <= 21*m.  A start
    that has not descended must consequently satisfy

        H_m - 1 <= 21*m / (12*start_s + 3).

    A strict rise has an additional 12*H_m term because all X-values are
    congruent to 3 modulo 12.  The returned summary is
    (number_without_crossing, maximum_crossing_return, maximizers, survivors).
    """
    if limit < 1:
        raise ValueError("limit must be positive")

    no_crossing = 0
    maximum_crossing_return = 0
    maximizers: list[int] = []
    survivors: list[MarkerScaleCrossing] = []
    for start_s in range(1, limit + 1):
        crossing = first_marker_scale_crossing(start_s, max_returns)
        if crossing is None:
            no_crossing += 1
            continue

        if crossing.compensation > 21 * crossing.returns:
            raise AssertionError(crossing)
        if crossing.returns > maximum_crossing_return:
            maximum_crossing_return = crossing.returns
            maximizers = [start_s]
        elif crossing.returns == maximum_crossing_return:
            maximizers.append(start_s)

        start_x = 12 * start_s + 3
        endpoint_x = 12 * crossing.endpoint_s + 3
        predicted_endpoint = (
            start_x + crossing.compensation
        ) / crossing.inverse_scale
        if predicted_endpoint != endpoint_x:
            raise AssertionError((crossing, predicted_endpoint, endpoint_x))

        if endpoint_x >= start_x:
            survivors.append(crossing)
            if (
                crossing.inverse_scale - 1
                > Fraction(21 * crossing.returns, start_x)
            ):
                raise AssertionError(crossing)
            if endpoint_x > start_x and (
                crossing.compensation
                < start_x * (crossing.inverse_scale - 1)
                + 12 * crossing.inverse_scale
            ):
                raise AssertionError(crossing)

    return (
        no_crossing,
        maximum_crossing_return,
        tuple(maximizers),
        tuple(survivors),
    )


def scan_first_crossing_branch_words(
    max_branch_steps: int, max_returns: int
) -> tuple[
    int,
    int,
    int,
    Fraction,
    int,
    tuple[str, ...],
]:
    """Exhaust finite return words up to a first marker-scale crossing.

    The branch alphabet is truncated to branches having at most
    ``max_branch_steps`` shortcut steps.  The result is

        (visited_prefixes, crossings, survivors, best_ratio,
         best_start_s, best_word_labels),

    where best_ratio is Theta/B at the closest crossing found.  This is a
    finite audit only; neither truncation is used as a theorem.
    """
    if max_branch_steps < 2 or max_returns < 1:
        raise ValueError("the two bounds must be positive and nontrivial")

    branch_alphabet = branches_through(max_branch_steps)
    visited_prefixes = 0
    crossings = 0
    survivors = 0
    best_ratio = Fraction(-1)
    best_start_s = 0
    best_word_labels: tuple[str, ...] = ()

    def visit(
        prefix: tuple[Branch, ...], state: DriftState, remaining: int
    ) -> None:
        nonlocal visited_prefixes
        nonlocal crossings
        nonlocal survivors
        nonlocal best_ratio
        nonlocal best_start_s
        nonlocal best_word_labels

        for branch in branch_alphabet:
            visited_prefixes += 1
            extended_state = extend_drift(state, branch)
            extended_prefix = prefix + (branch,)
            if extended_state.inverse_scale > 1:
                crossings += 1
                word = compose_branch_word(extended_prefix)
                start_s = (
                    word.start_residue
                    if word.start_residue > 0
                    else word.modulus
                )
                start_x = 12 * start_s + 3
                ceiling = survival_ceiling(extended_state)
                if ceiling is None:
                    raise AssertionError(extended_state)
                ratio = ceiling / start_x
                if ratio >= 1:
                    survivors += 1
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_start_s = start_s
                    best_word_labels = tuple(
                        item.label for item in extended_prefix
                    )
            elif remaining > 1:
                visit(extended_prefix, extended_state, remaining - 1)

    visit((), DriftState(Fraction(1), Fraction(0)), max_returns)
    return (
        visited_prefixes,
        crossings,
        survivors,
        best_ratio,
        best_start_s,
        best_word_labels,
    )


def scan_first_crossing_words_by_total_steps(
    max_total_steps: int,
) -> tuple[
    int,
    int,
    int,
    int,
    int,
    Fraction,
    Fraction,
]:
    """Exhaust first crossings under an exact cumulative-step cap.

    The result is
    (visited_prefixes, crossings, fixed_floor_crossings,
     updated_floor_crossings, updated_floor_survivors,
     best_fixed_floor_ratio, best_updated_floor_ratio).
    """
    if max_total_steps < 2:
        raise ValueError("max_total_steps must be at least two")

    branch_alphabet = branches_through(max_total_steps)
    visited_prefixes = 0
    crossings = 0
    fixed_floor_crossings = 0
    updated_floor_crossings = 0
    updated_floor_survivors = 0
    best_fixed_floor_ratio = Fraction(-1)
    best_updated_floor_ratio = Fraction(-1)

    def visit(
        prefix: tuple[Branch, ...],
        state: DriftState,
        total_steps: int,
        previous_word: WordAffine | None,
    ) -> None:
        nonlocal visited_prefixes
        nonlocal crossings
        nonlocal fixed_floor_crossings
        nonlocal updated_floor_crossings
        nonlocal updated_floor_survivors
        nonlocal best_fixed_floor_ratio
        nonlocal best_updated_floor_ratio

        previous_floor = (
            previous_word.start_residue
            if previous_word is not None and previous_word.start_residue > 0
            else previous_word.modulus
            if previous_word is not None
            else 1
        )
        for branch in branch_alphabet:
            new_total_steps = total_steps + branch.steps
            if new_total_steps > max_total_steps:
                continue
            visited_prefixes += 1
            extended_prefix = prefix + (branch,)
            extended_state = extend_drift(state, branch)
            word = compose_branch_word(extended_prefix)
            floor = word.start_residue if word.start_residue > 0 else word.modulus

            if extended_state.inverse_scale > 1:
                crossings += 1
                ceiling = survival_ceiling(extended_state)
                if ceiling is None:
                    raise AssertionError(extended_state)
                ratio = ceiling / (12 * floor + 3)
                if floor > previous_floor:
                    updated_floor_crossings += 1
                    best_updated_floor_ratio = max(
                        best_updated_floor_ratio, ratio
                    )
                    if ratio >= 1:
                        updated_floor_survivors += 1
                else:
                    if floor != previous_floor:
                        raise AssertionError((previous_floor, floor, word))
                    fixed_floor_crossings += 1
                    best_fixed_floor_ratio = max(best_fixed_floor_ratio, ratio)
            else:
                visit(
                    extended_prefix,
                    extended_state,
                    new_total_steps,
                    word,
                )

    visit((), DriftState(Fraction(1), Fraction(0)), 0, None)
    return (
        visited_prefixes,
        crossings,
        fixed_floor_crossings,
        updated_floor_crossings,
        updated_floor_survivors,
        best_fixed_floor_ratio,
        best_updated_floor_ratio,
    )


def verify_updated_floor_first_crossings() -> None:
    """Verify the finite part of the updated-floor elimination lemma.

    The infinite part uses the published bound

        abs(2**Q - 3**A) > 2.56**A / 2  for A > 12.

    This function checks its elementary threshold consequence, the remaining
    exact power pairs, and every first-return word through the resulting
    cumulative shortcut-step cap Q=21.
    """
    # At A=16 the published exponential lower bound already exceeds the
    # necessary linear upper bound (57_344/3)*Q, using Q < 2*A+6.  The ratio only
    # grows thereafter because 2.56 exceeds the successive linear ratio.
    if (
        3 * 64**16
        <= 2 * FIRST_CROSSING_STEP_GAP_NUMERATOR * 38 * 25**16
    ):
        raise AssertionError("the A=16 threshold inequality failed")
    if Fraction(64, 25) <= Fraction(40, 38):
        raise AssertionError("the threshold inequality is not persistent")

    candidates: list[tuple[int, int, int]] = []
    for odd_steps in range(16):
        for total_steps in range(1, 36):
            power_two = 2**total_steps
            power_three = 3**odd_steps
            gap = power_two - power_three
            if not (0 < gap and power_two <= 64 * power_three):
                continue
            if 3 * gap < FIRST_CROSSING_STEP_GAP_NUMERATOR * total_steps:
                candidates.append((total_steps, odd_steps, gap))
    if not candidates or max(item[0] for item in candidates) != 19:
        raise AssertionError(candidates)

    scan = scan_first_crossing_words_by_total_steps(19)
    expected = (
        20_527,
        5_538,
        281,
        5_257,
        0,
        Fraction(17, 145),
        Fraction(81, 1105),
    )
    if scan != expected:
        raise AssertionError((scan, expected))


def sample_first_marker_crossings(
    trials: int,
    max_bits: int,
    seed: int,
    max_returns: int = 500,
) -> tuple[int, int, int, Fraction, tuple[int, int, int]]:
    """Sample first marker crossings reproducibly over varying bit lengths.

    This is exploratory evidence only.  The result is
    (no_crossing, survivors, latest_crossing, best_ratio,
    (best_start_s, best_return, best_endpoint_s)).
    """
    if trials < 1 or max_bits < 1 or max_returns < 1:
        raise ValueError("all sampling bounds must be positive")

    random = Random(seed)
    no_crossing = 0
    survivors = 0
    latest_crossing = 0
    best_ratio = Fraction(-1)
    best_data = (0, 0, 0)
    for _ in range(trials):
        bit_length = random.randrange(1, max_bits + 1)
        start_s = random.getrandbits(bit_length) or 1
        current_s = start_s
        modulus = 1
        multiplier = 1
        for return_count in range(1, max_returns + 1):
            data = first_return_formula(current_s)
            modulus *= 2**data.steps
            multiplier *= 3**data.odd_steps
            current_s = data.next_s
            if modulus <= multiplier:
                continue

            latest_crossing = max(latest_crossing, return_count)
            start_x = 12 * start_s + 3
            endpoint_x = 12 * current_s + 3
            numerator = modulus * endpoint_x - multiplier * start_x
            denominator = (modulus - multiplier) * start_x
            ratio = Fraction(numerator, denominator)
            if ratio > best_ratio:
                best_ratio = ratio
                best_data = (start_s, return_count, current_s)
            if current_s >= start_s:
                survivors += 1
            break
        else:
            no_crossing += 1

    return no_crossing, survivors, latest_crossing, best_ratio, best_data


def rational_log_bounds(value: int, terms: int = 80) -> tuple[Fraction, Fraction]:
    """Return rigorous rational lower and upper bounds for log(value)."""
    if value <= 0 or terms < 1:
        raise ValueError("value and terms must be positive")
    z = Fraction(value - 1, value + 1)
    lower = sum(
        (2 * z ** (2 * index + 1) / (2 * index + 1)
         for index in range(terms)),
        Fraction(0),
    )
    tail_upper = (
        2
        * z ** (2 * terms + 1)
        / ((2 * terms + 1) * (1 - z * z))
    )
    return lower, lower + tail_upper


def verify_fixed_floor_farey_reduction() -> None:
    """Audit the arithmetic behind the fixed-floor first-crossing lower bound.

    This uses the external verified absence of unknown paradoxical sequences at
    starts through 2.8e19.  Locally it checks all marker starts through 4614,
    rigorous log enclosures, and the neighboring Farey fractions that force
    the stated lower bounds on cumulative shortcut and odd steps.
    """
    marker_index_limit = (4_614 - 2) // 9
    scan = verify_first_marker_crossing_bound(marker_index_limit, 1_000)
    if scan[0] != 0 or scan[3]:
        raise AssertionError(scan)

    lower_log_2, upper_log_2 = rational_log_bounds(2)
    lower_log_3, upper_log_3 = rational_log_bounds(3)
    lower_numerator = 9_809_721_694
    lower_denominator = 6_189_245_291
    upper_numerator = 630_138_897
    upper_denominator = 397_573_379

    if (
        lower_denominator * upper_numerator
        - lower_numerator * upper_denominator
        != 1
    ):
        raise AssertionError("the Farey fractions are not neighbors")
    if (
        lower_numerator * upper_log_2
        - lower_denominator * lower_log_3
        >= 0
    ):
        raise AssertionError("the proposed lower fraction is not below log_2(3)")

    normalized_crossing_bound = Fraction(
        21, 2 * (4 * PARADOXICAL_VERIFIED_BOUND + 1)
    )
    upper_form_lower = (
        upper_numerator * lower_log_2
        - upper_denominator * upper_log_3
    )
    if upper_form_lower <= upper_numerator * normalized_crossing_bound:
        raise AssertionError("the upper Farey boundary is not separated")

    if (
        lower_numerator + upper_numerator
        != FIRST_CROSSING_Q_LOWER_BOUND
        or lower_denominator + upper_denominator
        != FIRST_CROSSING_A_LOWER_BOUND
    ):
        raise AssertionError("unexpected Farey mediant bounds")


def verify_counterexample_crossing_farey_reduction() -> None:
    """Audit the sharper bound for a first crossing from a counterexample.

    The external input is convergence verification for every start below
    2**71.  A marker lying on a counterexample orbit must therefore exceed
    that limit.  The local part combines this start bound with the amortized
    compensation rate and the next pair of neighboring Farey fractions.
    """
    lower_log_2, upper_log_2 = rational_log_bounds(2)
    lower_log_3, upper_log_3 = rational_log_bounds(3)
    lower_numerator = 9_809_721_694
    lower_denominator = 6_189_245_291
    upper_numerator = 10_439_860_591
    upper_denominator = 6_586_818_670

    if (
        lower_denominator * upper_numerator
        - lower_numerator * upper_denominator
        != 1
    ):
        raise AssertionError("the counterexample Farey fractions are not neighbors")
    if (
        lower_numerator * upper_log_2
        - lower_denominator * lower_log_3
        >= 0
    ):
        raise AssertionError("the proposed lower fraction is not below log_2(3)")

    marker_x_boundary = Fraction(4 * COLLATZ_VERIFIED_LIMIT + 1, 3)
    normalized_crossing_bound = AMORTIZED_COMPENSATION_RATE / (
        marker_x_boundary - MAX_FINAL_CROSSING_EXCESS
    )
    upper_form_lower = (
        upper_numerator * lower_log_2
        - upper_denominator * upper_log_3
    )
    if upper_form_lower <= upper_numerator * normalized_crossing_bound:
        raise AssertionError("the sharper upper Farey boundary is not separated")

    if (
        lower_numerator + upper_numerator
        != COUNTEREXAMPLE_CROSSING_Q_LOWER_BOUND
        or lower_denominator + upper_denominator
        != COUNTEREXAMPLE_CROSSING_A_LOWER_BOUND
    ):
        raise AssertionError("unexpected counterexample Farey mediant bounds")


def contraction_fixed_ceiling(branch: Branch) -> Fraction | None:
    """Positive fixed X-value of a net-contracting branch, if applicable."""
    affine = branch_affine(branch)
    if affine.modulus <= affine.multiplier:
        return None
    return Fraction(
        branch_integer_offset(branch) * affine.multiplier,
        affine.modulus - affine.multiplier,
    )


def contraction_endpoint_class(branch: Branch) -> tuple[int, int]:
    """Return the endpoint marker class v mod 3**a for a contracting branch."""
    affine = branch_affine(branch)
    if affine.modulus <= affine.multiplier:
        raise ValueError("the branch is not inverse-contracting")
    modulus = affine.multiplier
    return branch.base_output % modulus, modulus


def shifted_error_per_step(branch: Branch, shift: Fraction) -> Fraction:
    """Return B(q)/g for F(s)+q=lambda*(s+q+B(q))."""
    delta = branch_offset_class(branch)
    affine = branch_affine(branch)
    inverse_scale = Fraction(affine.modulus, affine.multiplier)
    input_offset = Fraction(2**delta + 2, 9)
    error = (
        input_offset
        - shift
        + (shift - Fraction(1, 4)) * inverse_scale
    )
    return error / branch.steps


def compose_branch_word(branches: tuple[Branch, ...]) -> WordAffine:
    """Build the unique congruence cylinder for a finite branch word."""
    if not branches:
        raise ValueError("a branch word must be nonempty")

    start_residue = 0
    modulus = 1
    multiplier = 1
    base_output = 0
    for branch in branches:
        branch_modulus = 2**branch.steps
        z_residue = (
            (branch.residue - base_output)
            * pow(multiplier, -1, branch_modulus)
        ) % branch_modulus
        start_residue += modulus * z_residue
        branch_input = base_output + multiplier * z_residue
        if (branch_input - branch.residue) % branch_modulus:
            raise AssertionError((branches, branch, branch_input))
        base_output = (
            branch.base_output
            + 3**branch.odd_steps
            * ((branch_input - branch.residue) // branch_modulus)
        )
        modulus *= branch_modulus
        multiplier *= 3**branch.odd_steps

    constant = modulus * base_output - multiplier * start_residue
    return WordAffine(
        start_residue,
        modulus,
        multiplier,
        constant,
        base_output,
    )


def word_endpoint_class(word: WordAffine) -> tuple[int, int]:
    """Return the exact endpoint class base_output mod 3**A of a word."""
    return word.base_output % word.multiplier, word.multiplier


def reverse_word_input(word: WordAffine, endpoint: int) -> int | None:
    """Invert an admissible word at an endpoint, or return None off its class."""
    numerator = word.modulus * endpoint - word.constant
    if numerator % word.multiplier:
        return None
    start = numerator // word.multiplier
    return start if start >= 0 else None


def least_positive_coprime_crt(
    first_residue: int,
    first_modulus: int,
    second_residue: int,
    second_modulus: int,
) -> int:
    """Return the least positive solution of two coprime congruences."""
    value = first_residue + first_modulus * (
        (second_residue - first_residue)
        * pow(first_modulus, -1, second_modulus)
        % second_modulus
    )
    return value if value else first_modulus * second_modulus


def least_positive_compatible_crt(
    first_residue: int,
    first_modulus: int,
    second_residue: int,
    second_modulus: int,
) -> tuple[int, int]:
    """Return the least positive solution and lcm for compatible congruences."""
    common = gcd(first_modulus, second_modulus)
    difference = second_residue - first_residue
    if difference % common:
        raise ValueError("the two congruences are incompatible")
    reduced_second_modulus = second_modulus // common
    lift = (
        difference
        // common
        * pow(first_modulus // common, -1, reduced_second_modulus)
    ) % reduced_second_modulus
    modulus = first_modulus * reduced_second_modulus
    value = (first_residue + first_modulus * lift) % modulus
    return (value if value else modulus), modulus


def two_sided_refinement_lift(
    old_endpoint: int,
    old_endpoint_modulus: int,
    old_start: int,
    old_start_modulus: int,
    old_central: int,
    new_endpoint: int,
    new_endpoint_modulus: int,
    new_start: int,
    new_start_modulus: int,
) -> int:
    """Return k in new_central=old_central+p*m*k for nested CRT data."""
    if (
        new_endpoint_modulus % old_endpoint_modulus
        or new_start_modulus % old_start_modulus
    ):
        raise ValueError("the refined moduli must contain the old moduli")
    endpoint_factor = new_endpoint_modulus // old_endpoint_modulus
    start_factor = new_start_modulus // old_start_modulus
    if (
        (new_endpoint - old_endpoint) % old_endpoint_modulus
        or (new_start - old_start) % old_start_modulus
    ):
        raise ValueError("the refined residues must contain the old residues")
    endpoint_lift = (
        new_endpoint - old_endpoint
    ) // old_endpoint_modulus
    start_lift = (new_start - old_start) // old_start_modulus
    endpoint_quotient = (
        old_central - old_endpoint
    ) // old_endpoint_modulus
    start_quotient = (old_central - old_start) // old_start_modulus
    lift_mod_endpoint_factor = (
        (endpoint_lift - endpoint_quotient)
        * pow(old_start_modulus, -1, endpoint_factor)
    ) % endpoint_factor
    lift_mod_start_factor = (
        (start_lift - start_quotient)
        * pow(old_endpoint_modulus, -1, start_factor)
    ) % start_factor
    return least_positive_coprime_crt(
        lift_mod_endpoint_factor,
        endpoint_factor,
        lift_mod_start_factor,
        start_factor,
    ) % (endpoint_factor * start_factor)


def equality_boundary_step(q: int) -> tuple[str, int] | None:
    """Advance one complete equality block, or stop off its two domains.

    The A-domain is odd and the B-domain is even, so a valid future branch is
    unique.  The returned value is the next integer q-boundary.
    """
    if q <= 0:
        raise ValueError("q must be positive")
    label = "A" if q % 2 else "B"
    input_base, input_power, output_power = EQUALITY_BOUNDARY_DATA[label]
    difference = q - input_base
    if difference < 0 or difference % 2**input_power:
        return None
    parameter = difference // 2**input_power
    return (
        label,
        EQUALITY_BOUNDARY_OUTPUT_BASE + 3**output_power * parameter,
    )


def equality_boundary_predecessors(q: int) -> tuple[tuple[str, int], ...]:
    """Return every positive one-block equality predecessor of q.

    The canonical A predecessor always exists on the common 3**17 endpoint
    class.  The nested B predecessor exists exactly when its quotient is
    divisible by three.
    """
    if q <= 0:
        raise ValueError("q must be positive")
    difference = q - EQUALITY_BOUNDARY_OUTPUT_BASE
    if difference < 0 or difference % 3**17:
        return ()
    quotient = difference // 3**17
    a_base, a_power, _ = EQUALITY_BOUNDARY_DATA["A"]
    result = [("A", a_base + 2**a_power * quotient)]
    if quotient % 3 == 0:
        b_base, b_power, _ = EQUALITY_BOUNDARY_DATA["B"]
        result.append(("B", b_base + 2**b_power * (quotient // 3)))
    return tuple(result)


def equality_boundary_quotient_transition(
    current_label: str,
    next_label: str,
) -> tuple[int, int, int, int]:
    """Return (u,g,v,P) for z=u+2**g*w -> z'=v+P*w.

    Here z parametrizes the current equality block and z' parametrizes the
    next one.  This is the exact two-state recursion behind a zero-lift tail.
    """
    if current_label not in EQUALITY_BOUNDARY_DATA:
        raise ValueError(current_label)
    if next_label not in EQUALITY_BOUNDARY_DATA:
        raise ValueError(next_label)
    _, _, current_output_power = EQUALITY_BOUNDARY_DATA[current_label]
    next_base, next_input_power, _ = EQUALITY_BOUNDARY_DATA[next_label]
    modulus = 2**next_input_power
    multiplier = 3**current_output_power
    residue = (
        (next_base - EQUALITY_BOUNDARY_OUTPUT_BASE)
        * pow(multiplier, -1, modulus)
    ) % modulus
    numerator = (
        EQUALITY_BOUNDARY_OUTPUT_BASE
        + multiplier * residue
        - next_base
    )
    if numerator % modulus:
        raise AssertionError((current_label, next_label, numerator))
    return residue, next_input_power, numerator // modulus, multiplier


def verify_equality_zero_tail_normal_form() -> None:
    """Collapse the four zero-tail quotient transitions to two integer rules.

    For current label X and quotient z, define

        Y_X = D*z + k_X.

    The next-label A rule has no additive term; the next-label B rule has the
    single common additive term 252469.  This exact normalization exposes the
    valuation obstruction in a zero tail: entering A requires 2**27 | Y,
    whereas entering B requires 2**28 | 3**a_X*Y+252469.
    """
    coordinate_modulus = EQUALITY_ZERO_COORDINATE_MODULUS
    offsets = EQUALITY_ZERO_COORDINATE_OFFSETS
    increment = EQUALITY_ZERO_COORDINATE_INCREMENT
    if offsets["A"] != 3 * offsets["B"]:
        raise AssertionError(offsets)
    for current_label in "AB":
        for next_label in "AB":
            residue, power, base_output, multiplier = (
                equality_boundary_quotient_transition(
                    current_label,
                    next_label,
                )
            )
            additive = increment if next_label == "B" else 0
            numerator = (
                multiplier
                * (coordinate_modulus * residue + offsets[current_label])
                + additive
            )
            denominator = 2**power
            if numerator % denominator:
                raise AssertionError(
                    (current_label, next_label, numerator, denominator)
                )
            expected = (
                coordinate_modulus * base_output + offsets[next_label]
            )
            if numerator // denominator != expected:
                raise AssertionError(
                    (current_label, next_label, numerator // denominator, expected)
                )

    # An all-A zero tail would require divisibility by arbitrarily high powers
    # of two.  An all-B tail would force
    # (3**18-2**28)*Y+252469 to be divisible by 2**(28*r) for every r; the
    # positive integer on the left cannot vanish.  Thus an infinite zero tail,
    # if one exists, must use both labels infinitely often.
    if 3**18 - 2**28 <= 0:
        raise AssertionError("the B-only obstruction must be positive")


def equality_b_return_run_affine(a_run: int) -> BranchAffine:
    """Return the B-to-next-B map with exactly a_run intervening A states.

    In the zero-tail Y-coordinate the result is

        (3**(18+17*r) * Y + 252469*2**(27*r))
        / 2**(28+27*r).

    In particular, every run length has the same normalized additive term
    252469/2**28.
    """
    if a_run < 0:
        raise ValueError("a_run must be nonnegative")
    return BranchAffine(
        2 ** (28 + 27 * a_run),
        3 ** (18 + 17 * a_run),
        EQUALITY_ZERO_COORDINATE_INCREMENT * 2 ** (27 * a_run),
    )


def equality_b_return_run_domain(a_run: int) -> tuple[int, int]:
    """Return the exact 2-adic input class for one B-return run.

    A valid run with r intervening A states has

        v2(Y) = 27*r

    and, after removing that power of two, its odd part is the unique class

        -252469 * 3**(-(18+17*r)) mod 2**28.
    """
    if a_run < 0:
        raise ValueError("a_run must be nonnegative")
    odd_modulus = 2**28
    multiplier = pow(3, 18 + 17 * a_run, odd_modulus)
    odd_part = (
        -EQUALITY_ZERO_COORDINATE_INCREMENT
        * pow(multiplier, -1, odd_modulus)
    ) % odd_modulus
    scale = 2 ** (27 * a_run)
    return scale * odd_part, scale * odd_modulus


def equality_b_return_step(y: int) -> tuple[int, int] | None:
    """Advance the deterministic B-return zero-tail map when it is defined."""
    if y <= 0:
        raise ValueError("y must be positive")
    valuation = v2(y)
    if valuation % 27:
        return None
    a_run = valuation // 27
    affine = equality_b_return_run_affine(a_run)
    numerator = affine.multiplier * y + affine.constant
    if numerator % affine.modulus:
        return None
    return a_run, numerator // affine.modulus


def equality_b_inverse_predecessor(
    endpoint: int,
    a_run: int,
) -> int | None:
    """Return the positive B predecessor with the requested run, if any."""
    if endpoint <= 0:
        raise ValueError("endpoint must be positive")
    affine = equality_b_return_run_affine(a_run)
    numerator = affine.modulus * endpoint - affine.constant
    if numerator <= 0 or numerator % affine.multiplier:
        return None
    predecessor = numerator // affine.multiplier
    if equality_b_return_step(predecessor) != (a_run, endpoint):
        return None
    return predecessor


def equality_b_return_word_affine(a_runs: tuple[int, ...]) -> BranchAffine:
    """Compose a nonempty finite word of B-return A-run lengths."""
    if not a_runs:
        raise ValueError("a_runs must be nonempty")
    modulus = 1
    multiplier = 1
    constant = 0
    for a_run in a_runs:
        branch = equality_b_return_run_affine(a_run)
        constant = branch.multiplier * constant + branch.constant * modulus
        multiplier = branch.multiplier * multiplier
        modulus = branch.modulus * modulus
    return BranchAffine(modulus, multiplier, constant)


def equality_b_inverse_word_iterate(
    a_runs: tuple[int, ...],
    endpoint: int | Fraction,
    repetitions: int,
) -> Fraction:
    """Apply the inverse of one B-return word exactly several times.

    If the word map is F(Y)=(A*Y+C)/M, its inverse has the fixed point

        x_* = -C/(A-M)

    and the closed form

        F^{-k}(E) = x_* + (M/A)**k * (E-x_*).

    This is the exact obstruction used for a periodically repeating old-side
    zero-lift chain.  In particular, when A>M the inverse iterates converge to
    the negative fixed point, so only finitely many of them can stay positive.
    """
    if repetitions < 0:
        raise ValueError("repetitions must be nonnegative")
    affine = equality_b_return_word_affine(a_runs)
    difference = affine.multiplier - affine.modulus
    if difference == 0:
        raise AssertionError("distinct powers of 2 and 3 cannot be equal")
    fixed_point = Fraction(-affine.constant, difference)
    inverse_multiplier = Fraction(affine.modulus, affine.multiplier)
    endpoint_fraction = Fraction(endpoint)
    return fixed_point + inverse_multiplier**repetitions * (
        endpoint_fraction - fixed_point
    )


def equality_b_inverse_chain_energy(
    prepended_runs: tuple[int, ...],
    endpoint: int | Fraction,
) -> tuple[Fraction, Fraction, Fraction]:
    """Return the old value, coefficient product, and weighted prefix sum.

    Runs are listed in prepend order, from the run nearest the endpoint toward
    the old side.  With S_r=A_r/M_r, P_0=1 and

        P_i = product(S_{r_j}, 0 <= j < i),

    the exact inverse recurrence z_{i+1}=S_r**(-1)*(z_i-eta) gives

        endpoint = P_n*old_value + eta*sum(P_i, 0 <= i < n).

    A positive integer zero-lift chain must therefore have a finite weighted
    prefix sum strictly below endpoint/eta.  The identity is exact over the
    rationals and does not assume periodicity.
    """
    value = Fraction(endpoint)
    if value <= 0:
        raise ValueError("endpoint must be positive")
    coefficient_product = Fraction(1)
    weighted_prefix_sum = Fraction(0)
    eta = Fraction(EQUALITY_ZERO_COORDINATE_INCREMENT, 2**28)
    for a_run in prepended_runs:
        branch = equality_b_return_run_affine(a_run)
        weighted_prefix_sum += coefficient_product
        value = Fraction(
            branch.modulus * value - branch.constant,
            branch.multiplier,
        )
        coefficient_product *= Fraction(
            branch.multiplier,
            branch.modulus,
        )
    if Fraction(endpoint) != (
        coefficient_product * value + eta * weighted_prefix_sum
    ):
        raise AssertionError(
            (
                prepended_runs,
                endpoint,
                value,
                coefficient_product,
                weighted_prefix_sum,
            )
        )
    return value, coefficient_product, weighted_prefix_sum


def equality_b_return_word_domain(
    a_runs: tuple[int, ...],
) -> tuple[int, int]:
    """Return the unique 2-adic input cylinder for a finite run word."""
    affine = equality_b_return_word_affine(a_runs)
    residue = (
        -affine.constant * pow(affine.multiplier, -1, affine.modulus)
    ) % affine.modulus
    return residue, affine.modulus


def equality_b_return_word_endpoint_class(
    a_runs: tuple[int, ...],
) -> tuple[int, int]:
    """Return the exact 3-adic endpoint class of a finite run word.

    If the word map is (A*Y+C)/M, every integral endpoint Z satisfies

        M*Z == C (mod A).
    """
    if not a_runs:
        return 0, 1
    affine = equality_b_return_word_affine(a_runs)
    residue = (
        affine.constant
        * pow(affine.modulus, -1, affine.multiplier)
    ) % affine.multiplier
    return residue, affine.multiplier


def equality_b_two_sided_center_class(
    past_runs: tuple[int, ...],
    future_runs: tuple[int, ...],
) -> tuple[int, int]:
    """Return the least positive B state matching past and future run words.

    The future word fixes a 2-adic input cylinder, the past word fixes a
    3-adic endpoint cylinder, and every center is in the common B-coordinate
    class modulo D.  The returned modulus is their exact compatible lcm.
    """
    if future_runs:
        future_residue, future_modulus = equality_b_return_word_domain(
            future_runs
        )
    else:
        future_residue, future_modulus = 0, 1
    b_center, b_future_modulus = least_positive_compatible_crt(
        future_residue,
        future_modulus,
        EQUALITY_ZERO_COORDINATE_OFFSETS["B"],
        EQUALITY_ZERO_COORDINATE_MODULUS,
    )
    past_residue, past_modulus = equality_b_return_word_endpoint_class(
        past_runs
    )
    return least_positive_compatible_crt(
        b_center,
        b_future_modulus,
        past_residue,
        past_modulus,
    )


def equality_b_endpoint_prepend_lift(
    suffix_runs: tuple[int, ...],
    previous_run: int,
) -> tuple[int, int, int]:
    """Prepend one run to a 3-adic endpoint cylinder.

    Returns (lift, new_endpoint_residue, new_reverse_base).  A zero lift means
    that the same least endpoint has one more integral predecessor.
    """
    if previous_run < 0:
        raise ValueError("run lengths must be nonnegative")
    if suffix_runs:
        suffix = equality_b_return_word_affine(suffix_runs)
        endpoint, endpoint_modulus = (
            equality_b_return_word_endpoint_class(suffix_runs)
        )
        reverse_numerator = (
            suffix.modulus * endpoint - suffix.constant
        )
        if reverse_numerator % suffix.multiplier:
            raise AssertionError((suffix_runs, endpoint))
        reverse_base = reverse_numerator // suffix.multiplier
        suffix_modulus = suffix.modulus
    else:
        endpoint = 0
        endpoint_modulus = 1
        reverse_base = 0
        suffix_modulus = 1

    branch = equality_b_return_run_affine(previous_run)
    lift = (
        (branch.constant - branch.modulus * reverse_base)
        * pow(
            suffix_modulus * branch.modulus,
            -1,
            branch.multiplier,
        )
    ) % branch.multiplier
    new_endpoint = endpoint + endpoint_modulus * lift
    numerator = (
        branch.modulus * reverse_base
        + suffix_modulus * branch.modulus * lift
        - branch.constant
    )
    if numerator % branch.multiplier:
        raise AssertionError((suffix_runs, previous_run, lift))
    new_reverse_base = numerator // branch.multiplier
    return lift, new_endpoint, new_reverse_base


def equality_b_endpoint_coordinate_monotonicity_counterexample(
    max_length: int,
) -> tuple[
    int,
    int,
    tuple[int, ...],
    tuple[int, ...],
    int,
    int,
] | None:
    """Return the first finite 9-to-10 endpoint decrease, if one is found."""
    from itertools import product

    if max_length < 0:
        raise ValueError("max_length must be nonnegative")
    for length in range(1, max_length + 1):
        for word in product((9, 10), repeat=length):
            if 9 not in word:
                continue
            endpoint_nine = equality_b_return_word_endpoint_class(word)[0]
            for position, a_run in enumerate(word):
                if a_run != 9:
                    continue
                changed = (
                    word[:position]
                    + (10,)
                    + word[position + 1 :]
                )
                endpoint_ten = equality_b_return_word_endpoint_class(
                    changed
                )[0]
                if endpoint_ten < endpoint_nine:
                    return (
                        length,
                        position,
                        word,
                        changed,
                        endpoint_nine,
                        endpoint_ten,
                    )
    return None


def equality_b_endpoint_descent_counterexample(
    max_length: int,
) -> tuple[int, tuple[int, ...], int] | None:
    """Find a 9/10 endpoint word with no endpoint-lowering 10-to-9 move.

    Coordinatewise monotonicity is false, but global all-nine minimality only
    needs the weaker descent property: every word containing a 10 has at least
    one 10-coordinate whose replacement by 9 lowers the endpoint.  Iterating
    such moves would reach the all-nine word through a strictly decreasing
    chain.  This exhaustive routine tests that exact property on short words.
    """
    if max_length < 0:
        raise ValueError("max_length must be nonnegative")
    for length in range(1, max_length + 1):
        endpoints = []
        for mask in range(1 << length):
            word = tuple(
                9 + ((mask >> (length - 1 - position)) & 1)
                for position in range(length)
            )
            endpoints.append(
                equality_b_return_word_endpoint_class(word)[0]
            )
        for mask, endpoint in enumerate(endpoints[1:], start=1):
            has_descent = any(
                endpoints[mask ^ (1 << bit)] < endpoint
                for bit in range(length)
                if mask & (1 << bit)
            )
            if not has_descent:
                word = tuple(
                    9 + ((mask >> (length - 1 - position)) & 1)
                    for position in range(length)
                )
                return length, word, endpoint
    return None


def equality_b_adjacent_ten_descent_counterexample(
    max_length: int,
) -> tuple[int, tuple[int, ...], int] | None:
    """Find adjacent 10-runs for which neither 10-to-9 move descends."""
    if max_length < 0:
        raise ValueError("max_length must be nonnegative")
    for length in range(2, max_length + 1):
        endpoints = []
        for mask in range(1 << length):
            word = tuple(
                9 + ((mask >> (length - 1 - position)) & 1)
                for position in range(length)
            )
            endpoints.append(
                equality_b_return_word_endpoint_class(word)[0]
            )
        for mask, endpoint in enumerate(endpoints):
            for bit in range(length - 1):
                pair = 3 << bit
                if mask & pair != pair:
                    continue
                if (
                    endpoints[mask ^ (1 << bit)] >= endpoint
                    and endpoints[mask ^ (1 << (bit + 1))] >= endpoint
                ):
                    word = tuple(
                        9
                        + ((mask >> (length - 1 - position)) & 1)
                        for position in range(length)
                    )
                    chronological_position = length - 2 - bit
                    return length, word, chronological_position
    return None


def equality_b_endpoint_middle_monotonicity_counterexample(
    half_length: int,
) -> tuple[tuple[int, ...], tuple[int, ...], int, int] | None:
    """Search a central 9-to-10 endpoint decrease by meet in the middle.

    The tested words have ``half_length`` runs on each side of the changed
    central run.  A direct scan has 2**(2*half_length) pairs.  Splitting the
    endpoint lift into its lower 188 ternary digits and the older-prefix
    quotient turns the necessary top-17-zero condition into a circular
    interval query.  Sorting each fixed-count prefix group therefore checks
    the whole pair space using only O(2**half_length) stored states.

    Returns ``(word_with_9, word_with_10, endpoint_9, endpoint_10)`` for the
    first exact decrease, or ``None`` after an exhaustive search.
    """
    from bisect import bisect_left, bisect_right
    from itertools import product

    if half_length < 1:
        raise ValueError("half_length must be positive")

    short_power = 3**171
    extra_ternary = 3**17
    long_power = short_power * extra_ternary
    extra_binary = 2**27
    run_ten_modulus = 2**298
    eta_denominator = 2**28
    increment = EQUALITY_ZERO_COORDINATE_INCREMENT

    prefix_groups: dict[int, list[tuple[int, tuple[int, ...]]]] = {
        count: [] for count in range(half_length + 1)
    }
    suffix_groups: dict[int, list[tuple[int, tuple[int, ...]]]] = {
        count: [] for count in range(half_length + 1)
    }
    for word in product((9, 10), repeat=half_length):
        affine = equality_b_return_word_affine(word)
        ten_count = word.count(10)
        prefix_groups[ten_count].append((affine.constant, word))
        endpoint = equality_b_return_word_endpoint_class(word)[0]
        reverse_base = (
            affine.modulus * endpoint - affine.constant
        ) // affine.multiplier
        suffix_groups[ten_count].append((reverse_base, word))

    for prefix_tens, prefixes in prefix_groups.items():
        prefix_endpoint_modulus = 3 ** (
            171 * half_length + 17 * prefix_tens
        )
        prefix_input_modulus = 2 ** (
            271 * half_length + 27 * prefix_tens
        )
        for suffix_tens, suffixes in suffix_groups.items():
            suffix_input_modulus = 2 ** (
                271 * half_length + 27 * suffix_tens
            )
            prefix_scale_inverse = pow(
                run_ten_modulus
                * prefix_input_modulus
                * suffix_input_modulus,
                -1,
                prefix_endpoint_modulus,
            )
            prefix_entries = sorted(
                (
                    constant * prefix_scale_inverse
                    % prefix_endpoint_modulus,
                    word,
                )
                for constant, word in prefixes
            )
            prefix_values = [entry[0] for entry in prefix_entries]

            combined_modulus = (
                long_power * prefix_endpoint_modulus
            )
            suffix_scale_inverse = pow(
                eta_denominator * suffix_input_modulus,
                -1,
                combined_modulus,
            )
            for reverse_base, suffix in suffixes:
                ternary_value = (
                    (increment - eta_denominator * reverse_base)
                    * suffix_scale_inverse
                ) % combined_modulus
                long_digit = ternary_value % long_power
                short_digit = ternary_value % short_power
                bridge_digit = (
                    long_digit - short_digit
                ) // short_power
                upper_tail = (
                    ternary_value - long_digit
                ) // long_power

                maximum_small_lift = (
                    prefix_endpoint_modulus - 1 - bridge_digit
                ) // extra_ternary
                interval_start = (-upper_tail) % prefix_endpoint_modulus
                interval_end = interval_start + maximum_small_lift
                if interval_end < prefix_endpoint_modulus:
                    intervals = ((interval_start, interval_end),)
                else:
                    intervals = (
                        (interval_start, prefix_endpoint_modulus - 1),
                        (0, interval_end - prefix_endpoint_modulus),
                    )

                for lower, upper in intervals:
                    left = bisect_left(prefix_values, lower)
                    right = bisect_right(prefix_values, upper)
                    for index in range(left, right):
                        prefix_value, prefix = prefix_entries[index]
                        long_upper_digit = (
                            upper_tail + prefix_value
                        ) % prefix_endpoint_modulus
                        short_prefix_value = (
                            extra_binary * prefix_value
                        ) % prefix_endpoint_modulus
                        short_upper_digit = (
                            bridge_digit
                            + extra_ternary * upper_tail
                            + short_prefix_value
                        ) % prefix_endpoint_modulus
                        if (
                            bridge_digit
                            + extra_ternary * long_upper_digit
                            >= short_upper_digit
                        ):
                            continue

                        word_nine = prefix + (9,) + suffix
                        word_ten = prefix + (10,) + suffix
                        endpoint_nine = (
                            equality_b_return_word_endpoint_class(
                                word_nine
                            )[0]
                        )
                        endpoint_ten = (
                            equality_b_return_word_endpoint_class(
                                word_ten
                            )[0]
                        )
                        if not endpoint_ten < endpoint_nine:
                            raise AssertionError(
                                (
                                    word_nine,
                                    word_ten,
                                    endpoint_nine,
                                    endpoint_ten,
                                )
                            )
                        return (
                            word_nine,
                            word_ten,
                            endpoint_nine,
                            endpoint_ten,
                        )
    return None


def equality_b_adjacent_ten_middle_counterexample(
    half_length: int,
) -> tuple[tuple[int, ...], int, int, int] | None:
    """Search a central adjacent-ten descent obstruction exactly.

    Tested words have the form ``prefix + (10, 10) + tail``, with equally
    long prefix and tail.  The first interval screen finds pairs for which
    replacing the older central 10 by 9 raises the endpoint.  Direct CRT
    evaluation then checks whether replacing the newer central 10 also raises
    it.  Thus a returned word refutes the adjacent-ten descent conjecture.
    """
    from bisect import bisect_left, bisect_right
    from itertools import product

    if half_length < 1:
        raise ValueError("half_length must be positive")

    short_power = 3**171
    extra_ternary = 3**17
    long_power = short_power * extra_ternary
    extra_binary = 2**27
    run_ten_modulus = 2**298
    eta_denominator = 2**28
    increment = EQUALITY_ZERO_COORDINATE_INCREMENT

    prefix_groups: dict[int, list[tuple[int, tuple[int, ...]]]] = {
        count: [] for count in range(half_length + 1)
    }
    suffix_groups: dict[int, list[tuple[int, tuple[int, ...]]]] = {
        count: [] for count in range(1, half_length + 2)
    }
    for word in product((9, 10), repeat=half_length):
        prefix_affine = equality_b_return_word_affine(word)
        prefix_groups[word.count(10)].append(
            (prefix_affine.constant, word)
        )

        suffix = (10,) + word
        suffix_affine = equality_b_return_word_affine(suffix)
        suffix_endpoint = equality_b_return_word_endpoint_class(suffix)[0]
        reverse_base = (
            suffix_affine.modulus * suffix_endpoint
            - suffix_affine.constant
        ) // suffix_affine.multiplier
        suffix_groups[suffix.count(10)].append((reverse_base, word))

    for prefix_tens, prefixes in prefix_groups.items():
        prefix_endpoint_modulus = 3 ** (
            171 * half_length + 17 * prefix_tens
        )
        prefix_input_modulus = 2 ** (
            271 * half_length + 27 * prefix_tens
        )
        for suffix_tens, suffixes in suffix_groups.items():
            suffix_input_modulus = 2 ** (
                271 * (half_length + 1) + 27 * suffix_tens
            )
            prefix_scale_inverse = pow(
                run_ten_modulus
                * prefix_input_modulus
                * suffix_input_modulus,
                -1,
                prefix_endpoint_modulus,
            )
            prefix_entries = sorted(
                (
                    constant * prefix_scale_inverse
                    % prefix_endpoint_modulus,
                    prefix,
                )
                for constant, prefix in prefixes
            )
            prefix_values = [entry[0] for entry in prefix_entries]

            combined_modulus = long_power * prefix_endpoint_modulus
            suffix_scale_inverse = pow(
                eta_denominator * suffix_input_modulus,
                -1,
                combined_modulus,
            )
            for reverse_base, tail in suffixes:
                ternary_value = (
                    (increment - eta_denominator * reverse_base)
                    * suffix_scale_inverse
                ) % combined_modulus
                long_digit = ternary_value % long_power
                short_digit = ternary_value % short_power
                bridge_digit = (
                    long_digit - short_digit
                ) // short_power
                upper_tail = (
                    ternary_value - long_digit
                ) // long_power

                maximum_small_lift = (
                    prefix_endpoint_modulus - 1 - bridge_digit
                ) // extra_ternary
                interval_start = (-upper_tail) % prefix_endpoint_modulus
                interval_end = interval_start + maximum_small_lift
                if interval_end < prefix_endpoint_modulus:
                    intervals = ((interval_start, interval_end),)
                else:
                    intervals = (
                        (interval_start, prefix_endpoint_modulus - 1),
                        (0, interval_end - prefix_endpoint_modulus),
                    )

                for lower, upper in intervals:
                    left = bisect_left(prefix_values, lower)
                    right = bisect_right(prefix_values, upper)
                    for index in range(left, right):
                        prefix_value, prefix = prefix_entries[index]
                        long_upper_digit = (
                            upper_tail + prefix_value
                        ) % prefix_endpoint_modulus
                        short_upper_digit = (
                            bridge_digit
                            + extra_ternary * upper_tail
                            + extra_binary * prefix_value
                        ) % prefix_endpoint_modulus
                        if (
                            bridge_digit
                            + extra_ternary * long_upper_digit
                            >= short_upper_digit
                        ):
                            continue

                        word_pair = prefix + (10, 10) + tail
                        word_older_nine = prefix + (9, 10) + tail
                        word_newer_nine = prefix + (10, 9) + tail
                        endpoint_pair = (
                            equality_b_return_word_endpoint_class(word_pair)[0]
                        )
                        endpoint_older_nine = (
                            equality_b_return_word_endpoint_class(
                                word_older_nine
                            )[0]
                        )
                        endpoint_newer_nine = (
                            equality_b_return_word_endpoint_class(
                                word_newer_nine
                            )[0]
                        )
                        if not endpoint_pair < endpoint_older_nine:
                            raise AssertionError(
                                (word_pair, endpoint_pair, endpoint_older_nine)
                            )
                        if endpoint_pair < endpoint_newer_nine:
                            return (
                                word_pair,
                                endpoint_pair,
                                endpoint_older_nine,
                                endpoint_newer_nine,
                            )
    return None


def equality_b_binary_endpoint_minima_by_ten_count(
    length: int,
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Exactly minimize endpoints at every fixed number of 10-runs.

    Split the chronological word into an older prefix and newer suffix.  For
    Fixed numbers of 10-runs make both endpoint moduli fixed.  If the suffix
    endpoint data are ``(e_v, z_v)``, the full endpoint is

        e_v + A_v * ((T_u - z_v/M_v) mod A_u),

    where ``T_u=C_u/(M_u*M_v) mod A_u``.  Sorting the prefix values therefore
    reduces every suffix comparison to one clockwise nearest-neighbor query.
    The method stores O(2**ceil(n/2)) states instead of enumerating all 2**n
    full words.
    """
    from bisect import bisect_left
    from itertools import product

    if length < 1:
        raise ValueError("length must be positive")
    if length == 1:
        candidates = []
        for a_run in (9, 10):
            word = (a_run,)
            endpoint = equality_b_return_word_endpoint_class(word)[0]
            candidates.append((endpoint, word))
        return tuple(candidates)

    prefix_length = length // 2
    suffix_length = length - prefix_length
    prefix_groups: dict[int, list[tuple[int, tuple[int, ...]]]] = {
        count: [] for count in range(prefix_length + 1)
    }
    suffix_groups: dict[
        int,
        list[tuple[int, int, tuple[int, ...]]],
    ] = {
        count: [] for count in range(suffix_length + 1)
    }

    for prefix in product((9, 10), repeat=prefix_length):
        affine = equality_b_return_word_affine(prefix)
        prefix_groups[prefix.count(10)].append(
            (affine.constant, prefix)
        )
    for suffix in product((9, 10), repeat=suffix_length):
        affine = equality_b_return_word_affine(suffix)
        endpoint = equality_b_return_word_endpoint_class(suffix)[0]
        reverse_base = (
            affine.modulus * endpoint - affine.constant
        ) // affine.multiplier
        suffix_groups[suffix.count(10)].append(
            (endpoint, reverse_base, suffix)
        )

    best_by_tens: list[tuple[int, tuple[int, ...]] | None] = [
        None
    ] * (length + 1)
    for prefix_tens, prefixes in prefix_groups.items():
        prefix_endpoint_modulus = 3 ** (
            171 * prefix_length + 17 * prefix_tens
        )
        prefix_input_modulus = 2 ** (
            271 * prefix_length + 27 * prefix_tens
        )
        for suffix_tens, suffixes in suffix_groups.items():
            suffix_endpoint_modulus = 3 ** (
                171 * suffix_length + 17 * suffix_tens
            )
            suffix_input_modulus = 2 ** (
                271 * suffix_length + 27 * suffix_tens
            )
            prefix_scale_inverse = pow(
                prefix_input_modulus * suffix_input_modulus,
                -1,
                prefix_endpoint_modulus,
            )
            prefix_entries = sorted(
                (
                    constant * prefix_scale_inverse
                    % prefix_endpoint_modulus,
                    prefix,
                )
                for constant, prefix in prefixes
            )
            prefix_values = [entry[0] for entry in prefix_entries]
            suffix_scale_inverse = pow(
                suffix_input_modulus,
                -1,
                prefix_endpoint_modulus,
            )

            for endpoint, reverse_base, suffix in suffixes:
                target = (
                    reverse_base * suffix_scale_inverse
                ) % prefix_endpoint_modulus
                index = bisect_left(prefix_values, target)
                if index == len(prefix_entries):
                    index = 0
                prefix_value, prefix = prefix_entries[index]
                lift = (
                    prefix_value - target
                ) % prefix_endpoint_modulus
                full_endpoint = (
                    endpoint + suffix_endpoint_modulus * lift
                )
                candidate = (full_endpoint, prefix + suffix)
                total_tens = prefix_tens + suffix_tens
                best = best_by_tens[total_tens]
                if best is None or candidate < best:
                    best_by_tens[total_tens] = candidate

    if any(best is None for best in best_by_tens):
        raise AssertionError(length)
    return tuple(best for best in best_by_tens if best is not None)


def equality_b_binary_endpoint_minimum(
    length: int,
) -> tuple[int, tuple[int, ...]]:
    """Exactly minimize the endpoint over all length-n 9/10 words."""
    return min(equality_b_binary_endpoint_minima_by_ten_count(length))


def equality_b_binary_two_sided_minimum(
    radius: int,
) -> tuple[int, tuple[int, ...], tuple[int, ...], int]:
    """Exactly minimize the radius-r 9/10 two-sided center class.

    Past and future words are grouped by their number of 10-runs, which fixes
    both prime-power moduli.  Within each group the CRT lift is a clockwise
    nearest-neighbor problem modulo the past 3-power, so sorting reduces the
    comparison from 4**radius explicit pairs to grouped 2**radius searches.
    """
    from bisect import bisect_left
    from itertools import product

    if radius < 1:
        raise ValueError("radius must be positive")
    past_groups: dict[int, list[tuple[int, tuple[int, ...]]]] = {
        count: [] for count in range(radius + 1)
    }
    future_groups: dict[int, list[tuple[int, tuple[int, ...]]]] = {
        count: [] for count in range(radius + 1)
    }
    for bits in product((0, 1), repeat=radius):
        word = tuple(9 + bit for bit in bits)
        ten_count = sum(bits)
        endpoint, _ = equality_b_return_word_endpoint_class(word)
        past_groups[ten_count].append((endpoint, word))
        future_groups[ten_count].append(
            (equality_b_return_cylinder_data(word)[5], word)
        )

    coordinate_modulus = EQUALITY_ZERO_COORDINATE_MODULUS
    common_residue = EQUALITY_ZERO_COORDINATE_OFFSETS["B"] % 3
    best: tuple[int, tuple[int, ...], tuple[int, ...], int] | None = None
    for past_tens, past_entries in past_groups.items():
        past_exponent = 171 * radius + 17 * past_tens
        reduced_past_modulus = 3 ** (past_exponent - 1)
        for future_tens, future_entries in future_groups.items():
            future_exponent = 271 * radius + 27 * future_tens
            future_modulus = coordinate_modulus * 2**future_exponent
            inverse = pow(
                future_modulus // 3,
                -1,
                reduced_past_modulus,
            )
            transformed_past = sorted(
                (
                    inverse
                    * ((endpoint - common_residue) // 3)
                    % reduced_past_modulus,
                    word,
                )
                for endpoint, word in past_entries
            )
            transformed_values = tuple(
                value for value, _ in transformed_past
            )
            for future_center, future_word in future_entries:
                transformed_future = (
                    inverse
                    * ((future_center - common_residue) // 3)
                    % reduced_past_modulus
                )
                index = bisect_left(
                    transformed_values,
                    transformed_future,
                )
                if index == len(transformed_past):
                    index = 0
                transformed_past_value, past_word = transformed_past[index]
                lift = (
                    transformed_past_value - transformed_future
                ) % reduced_past_modulus
                center = future_center + future_modulus * lift
                total_modulus = future_modulus * reduced_past_modulus
                candidate = (
                    center,
                    past_word,
                    future_word,
                    total_modulus,
                )
                if best is None or center < best[0]:
                    best = candidate
    if best is None:
        raise AssertionError(radius)
    return best


def equality_b_return_cylinder_data(
    a_runs: tuple[int, ...],
) -> tuple[int, int, int, int, int, int, int]:
    """Return exact affine and least-B-start data for a finite run cylinder.

    The tuple is

        (residue, modulus, multiplier, constant, base_output,
         least_b_start, b_quotient),

    where least_b_start = residue + modulus*b_quotient and
    0 <= b_quotient < D.
    """
    if a_runs:
        affine = equality_b_return_word_affine(a_runs)
        residue, modulus = equality_b_return_word_domain(a_runs)
    else:
        affine = BranchAffine(1, 1, 0)
        residue, modulus = 0, 1
    numerator = affine.multiplier * residue + affine.constant
    if numerator % modulus:
        raise AssertionError((a_runs, residue, affine))
    base_output = numerator // modulus
    coordinate_modulus = EQUALITY_ZERO_COORDINATE_MODULUS
    b_offset = EQUALITY_ZERO_COORDINATE_OFFSETS["B"]
    least_b_start = least_positive_coprime_crt(
        residue,
        modulus,
        b_offset,
        coordinate_modulus,
    )
    b_quotient = (least_b_start - residue) // modulus
    if not 0 <= b_quotient < coordinate_modulus:
        raise AssertionError((a_runs, least_b_start, b_quotient))
    return (
        residue,
        modulus,
        affine.multiplier,
        affine.constant,
        base_output,
        least_b_start,
        b_quotient,
    )


def equality_b_return_extension_lift(
    a_runs: tuple[int, ...],
    next_run: int,
) -> tuple[int, int, int, int]:
    """Return the next 2-adic digit, CRT lift, new start, and new quotient.

    If the old least B-compatible start is B_n and its word modulus is M_n,
    appending next_run gives

        B_(n+1) = B_n + D*M_n*lift.

    The lift is the unique integer in [0, 2**(28+27*next_run)).
    """
    (
        old_residue,
        old_modulus,
        old_multiplier,
        _,
        old_base_output,
        old_start,
        old_quotient,
    ) = equality_b_return_cylinder_data(a_runs)
    next_residue, next_modulus = equality_b_return_run_domain(next_run)
    digit = (
        (next_residue - old_base_output)
        * pow(old_multiplier, -1, next_modulus)
    ) % next_modulus
    coordinate_modulus = EQUALITY_ZERO_COORDINATE_MODULUS
    lift = (
        (digit - old_quotient)
        * pow(coordinate_modulus, -1, next_modulus)
    ) % next_modulus
    new_start = old_start + old_modulus * coordinate_modulus * lift
    new_residue = old_residue + old_modulus * digit
    new_modulus = old_modulus * next_modulus
    new_quotient = (new_start - new_residue) // new_modulus
    if not 0 <= new_quotient < coordinate_modulus:
        raise AssertionError((a_runs, next_run, new_start, new_quotient))
    return digit, lift, new_start, new_quotient


def equality_b_alpha_bounds() -> tuple[Fraction, Fraction]:
    """Return certified rational lower and upper bounds for alpha."""
    # theta_lower < theta < theta_upper and alpha=1/theta-1.
    alpha_lower = Fraction(
        EQUALITY_THETA_UPPER_DENOMINATOR
        - EQUALITY_THETA_UPPER_NUMERATOR,
        EQUALITY_THETA_UPPER_NUMERATOR,
    )
    alpha_upper = Fraction(
        EQUALITY_THETA_LOWER_DENOMINATOR
        - EQUALITY_THETA_LOWER_NUMERATOR,
        EQUALITY_THETA_LOWER_NUMERATOR,
    )
    return alpha_lower, alpha_upper


def equality_b_repayment_ratio_bounds() -> tuple[Fraction, Fraction]:
    """Return certified bounds for the fastest r=9/10 surplus repayment.

    If a binary run interval lowers D=alpha*n-R by H>0 in L returns, then

        H <= (10-alpha)*L,

    so L/H >= 1/(10-alpha).  The returned pair brackets that reciprocal.
    """
    alpha_lower, alpha_upper = equality_b_alpha_bounds()
    return (
        1 / (10 - alpha_lower),
        1 / (10 - alpha_upper),
    )


def equality_b_entropy_height_rates() -> tuple[float, float, float]:
    """Return the forward, backward, and repayment logarithmic rates.

    For the r=9/10 alphabet, repeated future factors give the forward
    coefficient-surplus rate 270/b.  Repeated past factors give the sharper
    backward rate (171*log_2(3)-1)/b.  Multiplying the latter by the fastest
    repayment ratio gives the minimum return-length rate for an excursion
    that comes back to its previous surplus level.
    """
    b = 27 * log(2) - 17 * log(3)
    forward = 270 / b
    backward = (171 * log(3) / log(2) - 1) / b
    alpha = (18 * log(3) - 28 * log(2)) / b
    repayment = backward / (10 - alpha)
    return forward, backward, repayment


def equality_b_run_spike_rates() -> tuple[float, float]:
    """Return the surplus cost per unit of a long run, before and after it."""
    b = 27 * log(2) - 17 * log(3)
    return 27 * log(2) / b, 17 * log(3) / b


def binary_upper_tail_count(length: int, minimum_ones: int) -> int:
    """Count binary words with at least minimum_ones one-bits."""
    if length < 0 or not 0 <= minimum_ones <= length + 1:
        raise ValueError("invalid binary upper-tail parameters")
    return sum(
        comb(length, ones)
        for ones in range(minimum_ones, length + 1)
    )


def dense_window_count_lower_bound(
    length: int,
    ones: int,
    window: int,
    minimum_window_ones: int,
) -> int:
    """Lower-bound dense sliding windows using only the total one-count.

    At most 2*(window-1) one-bits can lie in the two boundary strips.
    Every remaining one occurs in exactly window full sliding windows.
    Comparing that incidence lower bound with the largest possible sum when
    only A windows are dense gives the returned certified lower bound.
    """
    if length < 1 or not 0 <= ones <= length:
        raise ValueError("invalid word statistics")
    if not 1 <= window <= length:
        raise ValueError("invalid window length")
    if not 1 <= minimum_window_ones <= window:
        raise ValueError("invalid density threshold")
    window_count = length - window + 1
    interior_ones = max(0, ones - 2 * (window - 1))
    incidence_lower = window * interior_ones
    sparse_ceiling = minimum_window_ones - 1
    numerator = incidence_lower - window_count * sparse_ceiling
    if numerator <= 0:
        return 0
    dense_advantage = window - sparse_ceiling
    return (numerator + dense_advantage - 1) // dense_advantage


def equality_b_dense_corridor_exponent(density: float) -> float:
    """Return the 3-adic gap exponent for density-typed 9/10 factors.

    A length-m factor with at least density*m ten-runs has a 3-adic endpoint
    gap of size at least 3**((171+17*density)*m).  The binary type class has
    exponential size 2**(H_2(density)*m), yielding the returned power of the
    corridor length when density is above one half.
    """
    if not 0.5 <= density < 1:
        raise ValueError("density must lie in [1/2,1)")
    if density == 0.5:
        entropy = 1.0
    else:
        entropy = -(
            density * log(density, 2)
            + (1 - density) * log(1 - density, 2)
        )
    return (171 + 17 * density) * log(3) / (entropy * log(2))


def equality_b_balanced_greedy_runs(length: int) -> tuple[int, ...]:
    """Return the certified least-surplus r=9/10 coefficient word."""
    if length < 0:
        raise ValueError("length must be nonnegative")
    alpha_lower, alpha_upper = equality_b_alpha_bounds()
    floors: list[int] = []
    for index in range(length + 1):
        lower_floor = (
            alpha_lower.numerator * index // alpha_lower.denominator
        )
        upper_floor = (
            alpha_upper.numerator * index // alpha_upper.denominator
        )
        if lower_floor != upper_floor:
            raise AssertionError(
                ("alpha enclosure does not certify this prefix", index)
            )
        floors.append(lower_floor)
    runs = tuple(
        floors[index + 1] - floors[index]
        for index in range(length)
    )
    if any(a_run not in (9, 10) for a_run in runs):
        raise AssertionError(runs)
    return runs


def binary_champernowne_prefix(length: int) -> tuple[int, ...]:
    """Return a prefix of 1,10,11,100,... concatenated in base two."""
    if length < 0:
        raise ValueError("length must be nonnegative")
    bits: list[int] = []
    value = 1
    while len(bits) < length:
        bits.extend(int(bit) for bit in f"{value:b}")
        value += 1
    return tuple(bits[:length])


def equality_b_high_complexity_balanced_runs(
    macro_count: int,
) -> tuple[int, ...]:
    """Return an explicit coefficient-balanced positive-complexity run word.

    Put delta=alpha-9 and lambda=4*delta-2=4*alpha-38.  A lower mechanical
    lambda-word chooses whether each four-run macro contains two or three 10s.
    An independent binary Champernowne control chooses one of two distinct
    permutations with that count.  Thus the coefficient discrepancy stays
    uniformly bounded while aligned run factors inherit every binary control
    factor and hence have exponential factor complexity.
    """
    if macro_count < 0:
        raise ValueError("macro_count must be nonnegative")
    alpha_lower, alpha_upper = equality_b_alpha_bounds()
    lambda_lower = 4 * alpha_lower - 38
    lambda_upper = 4 * alpha_upper - 38
    if not 0 < lambda_lower < lambda_upper < 1:
        raise AssertionError((lambda_lower, lambda_upper))

    floors: list[int] = []
    for index in range(macro_count + 1):
        lower_floor = (
            lambda_lower.numerator * index // lambda_lower.denominator
        )
        upper_floor = (
            lambda_upper.numerator * index // lambda_upper.denominator
        )
        if lower_floor != upper_floor:
            raise AssertionError(
                ("lambda enclosure does not certify this prefix", index)
            )
        floors.append(lower_floor)
    macro_types = tuple(
        floors[index + 1] - floors[index]
        for index in range(macro_count)
    )
    if any(macro_type not in (0, 1) for macro_type in macro_types):
        raise AssertionError(macro_types)

    controls = binary_champernowne_prefix(macro_count)
    macro_codes = {
        (0, 0): (10, 10, 9, 9),
        (0, 1): (10, 9, 10, 9),
        (1, 0): (10, 10, 10, 9),
        (1, 1): (10, 10, 9, 10),
    }
    return tuple(
        a_run
        for macro_type, control in zip(macro_types, controls, strict=True)
        for a_run in macro_codes[(macro_type, control)]
    )


def equality_b_run_parity_word(a_runs: tuple[int, ...]) -> str:
    """Expand arbitrary B-return A-run lengths to standard-step parities."""
    if any(a_run < 0 for a_run in a_runs):
        raise ValueError("run lengths must be nonnegative")
    return "".join(
        EQUALITY_PARITY_BLOCK_B + EQUALITY_PARITY_BLOCK_A * a_run
        for a_run in a_runs
    )


def equality_b_bounded_run_code_bounds(
    run_values: tuple[int, ...],
) -> tuple[int, int]:
    """Return the shortest and longest parity-code lengths for a run alphabet."""
    if not run_values or any(a_run < 0 for a_run in run_values):
        raise ValueError("run_values must be a nonempty nonnegative tuple")
    lengths = tuple(28 + 27 * a_run for a_run in run_values)
    return min(lengths), max(lengths)


def equality_b_run_factor_cover_length(
    factor_length: int,
    minimum_run: int,
) -> int:
    """Bound run symbols needed to determine one parity factor.

    A parity factor of length L starts at one offset inside a codeword and is
    contained in at most ceil(L / ell_min) + 2 consecutive run codewords,
    where ell_min=28+27*minimum_run.  This is the finite coding bound used to
    transfer superlinear factor complexity from a balanced Collatz parity word
    back to every bounded run alphabet.
    """
    if factor_length < 0 or minimum_run < 0:
        raise ValueError("factor_length and minimum_run must be nonnegative")
    minimum_code_length = 28 + 27 * minimum_run
    return (
        factor_length + minimum_code_length - 1
    ) // minimum_code_length + 2


def equality_b_balanced_parity_prefix(run_count: int) -> str:
    """Expand the certified least-surplus run prefix to standard parities.

    A run r contributes the current B equality block followed by r copies of
    A.  The returned word therefore records ordinary accelerated-Collatz
    parities, not merely the compressed equality alphabet.
    """
    runs = equality_b_balanced_greedy_runs(run_count)
    return equality_b_run_parity_word(runs)


def verify_equality_b_balanced_quasi_sturmian_certificate() -> None:
    """Audit the finite identities used in the quasi-Sturmian exclusion.

    The mathematical implication that an aperiodic morphic image of a
    Sturmian word is quasi-Sturmian is an external structure theorem.  This
    verifier checks the problem-specific inputs to that theorem and records a
    finite factor-complexity audit; the latter is evidence, not a replacement
    for the infinite theorem.
    """
    if (
        len(EQUALITY_RETURN_PARITY_C),
        EQUALITY_RETURN_PARITY_C.count("1"),
        len(EQUALITY_RETURN_PARITY_E),
        EQUALITY_RETURN_PARITY_E.count("1"),
    ) != (13, 8, 14, 9):
        raise AssertionError("unexpected C/E parity data")
    if (
        len(EQUALITY_PARITY_BLOCK_A),
        EQUALITY_PARITY_BLOCK_A.count("1"),
        len(EQUALITY_PARITY_BLOCK_B),
        EQUALITY_PARITY_BLOCK_B.count("1"),
    ) != (27, 17, 28, 18):
        raise AssertionError("unexpected A/B parity data")

    image_zero = EQUALITY_PARITY_BLOCK_B + EQUALITY_PARITY_BLOCK_A * 9
    image_one = EQUALITY_PARITY_BLOCK_B + EQUALITY_PARITY_BLOCK_A * 10
    if image_zero + image_one == image_one + image_zero:
        raise AssertionError("the parity morphism must be aperiodic")
    if (
        len(image_zero),
        image_zero.count("1"),
        len(image_one),
        image_one.count("1"),
    ) != (271, 171, 298, 188):
        raise AssertionError("unexpected run-morphism data")

    sample_runs = (0, 1, 9, 10)
    sample_parity = equality_b_run_parity_word(sample_runs)
    if len(sample_parity) != sum(28 + 27 * value for value in sample_runs):
        raise AssertionError("generic run-code length mismatch")
    if sample_parity.count("1") != sum(
        18 + 17 * value for value in sample_runs
    ):
        raise AssertionError("generic run-code weight mismatch")
    if equality_b_bounded_run_code_bounds((9, 10)) != (271, 298):
        raise AssertionError("unexpected bounded-run code lengths")
    for run_factor_length in (3, 10, 100):
        parity_factor_length = 271 * (run_factor_length - 2)
        if equality_b_run_factor_cover_length(
            parity_factor_length,
            minimum_run=9,
        ) != run_factor_length:
            raise AssertionError(
                (run_factor_length, parity_factor_length)
            )

    run_count = 100
    runs = equality_b_balanced_greedy_runs(run_count)
    extra_a = sum(a_run - 9 for a_run in runs)
    parity = equality_b_balanced_parity_prefix(run_count)
    if len(parity) != 271 * run_count + 27 * extra_a:
        raise AssertionError("parity length mismatch")
    if parity.count("1") != 171 * run_count + 17 * extra_a:
        raise AssertionError("parity weight mismatch")

    # This prefix already contains every observed factor at the listed
    # lengths.  The exact n+20 values are retained as a regression test only;
    # eventual n+c complexity in the proof comes from the structure theorem.
    for factor_length in (50, 100, 200, 500):
        complexity = len(
            {
                parity[index : index + factor_length]
                for index in range(len(parity) - factor_length + 1)
            }
        )
        if complexity != factor_length + 20:
            raise AssertionError((factor_length, complexity))


def verify_equality_b_high_complexity_balanced_certificate() -> None:
    """Audit the explicit balanced word with exponential run complexity.

    The infinite proof uses that the binary Champernowne word contains every
    finite binary factor.  This finite audit checks the four injective macros,
    the certified coefficient strip, and all control factors through length 8.
    """
    macro_count = 2_048
    runs = equality_b_high_complexity_balanced_runs(macro_count)
    if len(runs) != 4 * macro_count or any(
        a_run not in (9, 10) for a_run in runs
    ):
        raise AssertionError("unexpected high-complexity run word")
    allowed_macros = {
        (10, 10, 9, 9),
        (10, 9, 10, 9),
        (10, 10, 10, 9),
        (10, 10, 9, 10),
    }
    macros = tuple(
        runs[index : index + 4]
        for index in range(0, len(runs), 4)
    )
    if any(macro not in allowed_macros for macro in macros):
        raise AssertionError("unknown high-complexity macro")

    alpha_lower, alpha_upper = equality_b_alpha_bounds()
    cumulative_runs = 0
    for index, a_run in enumerate(runs, start=1):
        cumulative_runs += a_run
        discrepancy_lower = alpha_lower * index - cumulative_runs
        discrepancy_upper = alpha_upper * index - cumulative_runs
        if not -2 < discrepancy_lower < discrepancy_upper < 3:
            raise AssertionError(
                (index, discrepancy_lower, discrepancy_upper)
            )

    controls = binary_champernowne_prefix(macro_count)
    for factor_length in range(1, 9):
        control_complexity = len(
            {
                controls[index : index + factor_length]
                for index in range(macro_count - factor_length + 1)
            }
        )
        aligned_run_complexity = len(
            {
                runs[4 * index : 4 * (index + factor_length)]
                for index in range(macro_count - factor_length + 1)
            }
        )
        if control_complexity != 2**factor_length:
            raise AssertionError((factor_length, control_complexity))
        if aligned_run_complexity < control_complexity:
            raise AssertionError(
                (factor_length, control_complexity, aligned_run_complexity)
            )

    lift_scan = equality_b_run_lift_scan(runs[:500])
    if lift_scan[0] or lift_scan[4:] != (142_412, 142_436):
        raise AssertionError(lift_scan)


def equality_b_run_lift_scan(
    a_runs: tuple[int, ...],
) -> tuple[tuple[int, ...], int, int, int, int, int]:
    """Scan exact nested-CRT lifts along an arbitrary finite run word.

    Returns

        (zero_indices, min_lift_index, min_lift, min_modulus,
         final_modulus_bits, final_start_bits).
    """
    if any(a_run < 0 for a_run in a_runs):
        raise ValueError("run lengths must be nonnegative")
    runs = tuple(a_runs)
    coordinate_modulus = EQUALITY_ZERO_COORDINATE_MODULUS
    b_offset = EQUALITY_ZERO_COORDINATE_OFFSETS["B"]
    start_residue = 0
    word_modulus = 1
    word_multiplier = 1
    base_output = 0
    least_start = b_offset
    quotient = b_offset
    zero_indices: list[int] = []
    minimum_index = -1
    minimum_lift = 0
    minimum_modulus = 1
    for index, a_run in enumerate(runs):
        run_residue, run_modulus = equality_b_return_run_domain(a_run)
        digit = (
            (run_residue - base_output)
            * pow(word_multiplier, -1, run_modulus)
        ) % run_modulus
        lift = (
            (digit - quotient)
            * pow(coordinate_modulus, -1, run_modulus)
        ) % run_modulus
        if lift == 0:
            zero_indices.append(index)
        if (
            minimum_index < 0
            or lift * minimum_modulus < minimum_lift * run_modulus
        ):
            minimum_index = index
            minimum_lift = lift
            minimum_modulus = run_modulus

        least_start += word_modulus * coordinate_modulus * lift
        start_residue += word_modulus * digit
        branch = equality_b_return_run_affine(a_run)
        endpoint_numerator = (
            branch.multiplier
            * (base_output + word_multiplier * digit)
            + branch.constant
        )
        if endpoint_numerator % branch.modulus:
            raise AssertionError((index, a_run, endpoint_numerator))
        base_output = endpoint_numerator // branch.modulus
        word_multiplier *= branch.multiplier
        word_modulus *= branch.modulus
        quotient_numerator = (
            quotient + coordinate_modulus * lift - digit
        )
        if quotient_numerator % branch.modulus:
            raise AssertionError(
                (index, a_run, quotient_numerator, branch.modulus)
            )
        quotient = quotient_numerator // branch.modulus
        if not 0 <= quotient < coordinate_modulus:
            raise AssertionError((index, a_run, quotient))
        if least_start != start_residue + word_modulus * quotient:
            raise AssertionError((index, least_start, start_residue, quotient))
    return (
        tuple(zero_indices),
        minimum_index,
        minimum_lift,
        minimum_modulus,
        word_modulus.bit_length() - 1,
        least_start.bit_length(),
    )


def equality_b_balanced_greedy_lift_scan(
    length: int,
) -> tuple[tuple[int, ...], int, int, int, int, int]:
    """Scan exact CRT lifts along the least-surplus balanced run word."""
    return equality_b_run_lift_scan(
        equality_b_balanced_greedy_runs(length)
    )


def verify_equality_b_special_factor_gap_identities() -> None:
    """Audit exact 2-adic and 3-adic gaps at run-factor branches.

    If the same run factor w has two distinct right extensions s,t, the two
    starting B states differ with exact valuation

        v2(delta Y) = Q(w) + 27*min(s,t).

    If two occurrences of w have distinct preceding runs s,t, their starting
    B states instead satisfy

        v3(delta Y) = 18 + 17*min(s,t).

    These are the arithmetic counterparts of right- and left-special factors.
    """

    def apply_word(a_runs: tuple[int, ...], start: int) -> int:
        affine = equality_b_return_word_affine(a_runs)
        numerator = affine.multiplier * start + affine.constant
        if numerator % affine.modulus:
            raise AssertionError((a_runs, start, numerator, affine.modulus))
        return numerator // affine.modulus

    factor_words = ((9,), (9, 10), (10, 9, 9))
    extension_pairs = ((0, 1), (9, 10), (3, 12))
    for word in factor_words:
        word_steps = 28 * len(word) + 27 * sum(word)
        word_odds = 18 * len(word) + 17 * sum(word)
        for first_extension, second_extension in extension_pairs:
            first_start = equality_b_return_cylinder_data(
                word + (first_extension,)
            )[5]
            second_start = equality_b_return_cylinder_data(
                word + (second_extension,)
            )[5]
            start_difference = first_start - second_start
            if start_difference % 2**word_steps:
                raise AssertionError(
                    (word, first_extension, second_extension, start_difference)
                )
            quotient = start_difference // 2**word_steps
            first_endpoint = apply_word(word, first_start)
            second_endpoint = apply_word(word, second_start)
            if first_endpoint - second_endpoint != 3**word_odds * quotient:
                raise AssertionError(
                    (word, first_extension, second_extension, quotient)
                )
            expected_v2 = word_steps + 27 * min(
                first_extension,
                second_extension,
            )
            if v2(abs(start_difference)) != expected_v2:
                raise AssertionError(
                    (word, first_extension, second_extension, expected_v2)
                )

            first_previous_start = equality_b_return_cylinder_data(
                (first_extension,) + word
            )[5]
            second_previous_start = equality_b_return_cylinder_data(
                (second_extension,) + word
            )[5]
            first_current = apply_word(
                (first_extension,),
                first_previous_start,
            )
            second_current = apply_word(
                (second_extension,),
                second_previous_start,
            )
            expected_v3 = 18 + 17 * min(
                first_extension,
                second_extension,
            )
            if v3(first_current - second_current) != expected_v3:
                raise AssertionError(
                    (word, first_extension, second_extension, expected_v3)
                )


def verify_equality_b_factor_collision_divisibility() -> None:
    """Audit repeated-factor 2-adic gaps inside one exact finite orbit.

    This is the finite arithmetic certificate behind the entropy-height
    inequality in the notes: equal length-m run factors force their occurrence
    states to differ by a multiple of at least 2**(q_min*m).
    """
    runs = equality_b_high_complexity_balanced_runs(100)
    start = equality_b_return_cylinder_data(runs)[5]
    states = [start]
    current = start
    for expected_run in runs:
        step = equality_b_return_step(current)
        if step is None or step[0] != expected_run:
            raise AssertionError((expected_run, step))
        current = step[1]
        states.append(current)

    for factor_length in range(1, 21):
        first_positions: dict[tuple[int, ...], int] = {}
        certificate_found = False
        for index in range(len(runs) - factor_length + 1):
            factor = runs[index : index + factor_length]
            previous_index = first_positions.get(factor)
            if previous_index is None:
                first_positions[factor] = index
                continue
            difference = abs(states[index] - states[previous_index])
            factor_steps = 28 * factor_length + 27 * sum(factor)
            if difference == 0 or difference % 2**factor_steps:
                raise AssertionError(
                    (factor_length, previous_index, index, factor_steps)
                )
            certificate_found = True
            break
        if not certificate_found:
            raise AssertionError(("no repeated factor", factor_length))


def verify_equality_b_past_factor_collision_divisibility() -> None:
    """Audit the 3-adic half of the two-sided entropy-height bound.

    Equal length-m run factors ending at two orbit positions force the two
    endpoint states to differ by a multiple of

        3**(18*m + 17*sum(factor)).

    This is the backward counterpart of the 2-adic input-cylinder gap used
    by ``verify_equality_b_factor_collision_divisibility``.
    """
    runs = equality_b_high_complexity_balanced_runs(100)
    start = equality_b_return_cylinder_data(runs)[5]
    states = [start]
    current = start
    for expected_run in runs:
        step = equality_b_return_step(current)
        if step is None or step[0] != expected_run:
            raise AssertionError((expected_run, step))
        current = step[1]
        states.append(current)

    for factor_length in range(1, 21):
        first_endpoints: dict[tuple[int, ...], int] = {}
        certificate_found = False
        for start_index in range(len(runs) - factor_length + 1):
            factor = runs[start_index : start_index + factor_length]
            endpoint = start_index + factor_length
            previous_endpoint = first_endpoints.get(factor)
            if previous_endpoint is None:
                first_endpoints[factor] = endpoint
                continue
            difference = abs(states[endpoint] - states[previous_endpoint])
            factor_odds = 18 * factor_length + 17 * sum(factor)
            if difference == 0 or difference % 3**factor_odds:
                raise AssertionError(
                    (
                        factor_length,
                        previous_endpoint,
                        endpoint,
                        factor_odds,
                    )
                )
            certificate_found = True
            break
        if not certificate_found:
            raise AssertionError(("no repeated past factor", factor_length))


def verify_equality_b_repayment_excursion_constants() -> None:
    """Audit the certified constants in the r=9/10 repayment lemma."""
    ratio_lower, ratio_upper = equality_b_repayment_ratio_bounds()
    if not (
        Fraction(2_056_849, 1_000_000)
        < ratio_lower
        < ratio_upper
        < Fraction(2_056_850, 1_000_000)
    ):
        raise AssertionError((ratio_lower, ratio_upper))

    forward, backward, repayment = equality_b_entropy_height_rates()
    if not 7_001.17 < forward < 7_001.18:
        raise AssertionError(forward)
    if not 7_001.91 < backward < 7_001.92:
        raise AssertionError(backward)
    if not 14_401.88 < repayment < 14_401.89:
        raise AssertionError(repayment)
    before_run, after_run = equality_b_run_spike_rates()
    if not 485.28 < before_run < 485.29:
        raise AssertionError(before_run)
    if not 484.28 < after_run < 484.29:
        raise AssertionError(after_run)
    if abs((before_run - after_run) - 1) > 1e-12:
        raise AssertionError((before_run, after_run))

    # For every binary run interval, if T is the number of 10-runs and L
    # its length, then the exact symbolic drift is
    #
    #   D_start-D_end = T-(alpha-9)*L.
    #
    # Check the integer part of this identity and the extremal inequality
    # against a varied finite family; the proof for arbitrary words is the
    # same count R=9*L+T.
    test_words = (
        (9,),
        (10,),
        (9, 10, 10, 9, 10),
        equality_b_balanced_greedy_runs(100),
        equality_b_high_complexity_balanced_runs(25),
    )
    alpha_lower, alpha_upper = equality_b_alpha_bounds()
    for runs in test_words:
        length = len(runs)
        tens = runs.count(10)
        run_sum = sum(runs)
        if run_sum != 9 * length + tens:
            raise AssertionError((runs, run_sum, tens))
        drop_lower = Fraction(run_sum) - alpha_upper * length
        drop_upper = Fraction(run_sum) - alpha_lower * length
        count_lower = Fraction(tens) - (alpha_upper - 9) * length
        count_upper = Fraction(tens) - (alpha_lower - 9) * length
        if (drop_lower, drop_upper) != (count_lower, count_upper):
            raise AssertionError((runs, drop_lower, drop_upper))
        if drop_lower > 0 and drop_upper > (10 - alpha_lower) * length:
            raise AssertionError((runs, drop_upper))


def verify_equality_b_dense_corridor_counting() -> None:
    """Exhaustively audit the dense-window incidence and type bounds."""
    for length in range(1, 11):
        for minimum_ones in range(length + 2):
            expected = sum(
                1
                for mask in range(1 << length)
                if mask.bit_count() >= minimum_ones
            )
            observed = binary_upper_tail_count(length, minimum_ones)
            if observed != expected:
                raise AssertionError(
                    (length, minimum_ones, observed, expected)
                )

        for mask in range(1 << length):
            bits = tuple((mask >> index) & 1 for index in range(length))
            ones = sum(bits)
            for window in range(1, length + 1):
                window_sums = tuple(
                    sum(bits[start : start + window])
                    for start in range(length - window + 1)
                )
                for minimum_window_ones in range(1, window + 1):
                    actual = sum(
                        value >= minimum_window_ones
                        for value in window_sums
                    )
                    lower = dense_window_count_lower_bound(
                        length,
                        ones,
                        window,
                        minimum_window_ones,
                    )
                    if lower > actual:
                        raise AssertionError(
                            (
                                bits,
                                window,
                                minimum_window_ones,
                                lower,
                                actual,
                            )
                        )

    b = 27 * log(2) - 17 * log(3)
    alpha = (18 * log(3) - 28 * log(2)) / b
    repayment_density = alpha - 9
    exponent = equality_b_dense_corridor_exponent(repayment_density)
    if not 285.03 < exponent < 285.04:
        raise AssertionError(exponent)
    macroscopic_surplus_rate = (exponent - 1) / b
    if not 7_364.97 < macroscopic_surplus_rate < 7_364.99:
        raise AssertionError(macroscopic_surplus_rate)


def verify_equality_b_two_sided_run_classes() -> None:
    """Audit exact 2-adic/3-adic center classes and a monotonicity failure."""
    from itertools import product

    def apply_word(a_runs: tuple[int, ...], start: int) -> int:
        if not a_runs:
            return start
        affine = equality_b_return_word_affine(a_runs)
        numerator = affine.multiplier * start + affine.constant
        if numerator % affine.modulus:
            raise AssertionError((a_runs, start))
        return numerator // affine.modulus

    sample_pairs = (
        ((9,), (10,)),
        ((10, 9), (9, 10)),
        ((9, 10, 10, 9), (10, 9, 9, 10)),
    )
    for past, future in sample_pairs:
        center, center_modulus = equality_b_two_sided_center_class(
            past,
            future,
        )
        whole_start = equality_b_return_cylinder_data(past + future)[5]
        actual_center = apply_word(past, whole_start)
        if actual_center < center:
            raise AssertionError((past, future, center, actual_center))
        if (actual_center - center) % center_modulus:
            raise AssertionError((past, future, center, actual_center))

    expected_minimum_bits = (564, 1_107, 1_647, 2_191, 2_728, 3_272)
    for radius, expected_bits in enumerate(expected_minimum_bits, start=1):
        minimum, past_minimizer, future_minimizer, _ = (
            equality_b_binary_two_sided_minimum(radius)
        )
        all_nines = (9,) * radius
        if (past_minimizer, future_minimizer) != (
            all_nines,
            all_nines,
        ):
            raise AssertionError(
                (radius, past_minimizer, future_minimizer)
            )
        if minimum.bit_length() != expected_bits:
            raise AssertionError((radius, minimum, expected_bits))

    # The all-nine pair remains the global minimum through radius 14 in the
    # separate grouped scan, but coordinatewise monotonicity already fails at
    # radius 13.  Replacing the marked past 9 by 10 makes the least center
    # *smaller*, so no proof may assume that every 9->10 change raises it.
    future = (10, 10, 10, 9, 10, 10, 10, 9, 9, 9, 10, 10, 9)
    past_with_nine = (10, 9, 9, 10, 9, 9, 9, 9, 10, 10, 9, 10, 10)
    past_with_ten = (10, 9, 9, 10, 10, 9, 9, 9, 10, 10, 9, 10, 10)
    center_with_nine = equality_b_two_sided_center_class(
        past_with_nine,
        future,
    )[0]
    center_with_ten = equality_b_two_sided_center_class(
        past_with_ten,
        future,
    )[0]
    if not center_with_ten < center_with_nine:
        raise AssertionError(
            (center_with_nine, center_with_ten)
        )

    for length in range(1, 9):
        for word in product((9, 10), repeat=length):
            lift, endpoint, reverse_base = (
                equality_b_endpoint_prepend_lift(word[1:], word[0])
            )
            expected_endpoint, endpoint_modulus = (
                equality_b_return_word_endpoint_class(word)
            )
            if endpoint != expected_endpoint:
                raise AssertionError((word, endpoint, expected_endpoint))
            affine = equality_b_return_word_affine(word)
            expected_reverse = (
                affine.modulus * endpoint - affine.constant
            )
            if expected_reverse % affine.multiplier:
                raise AssertionError((word, expected_reverse))
            if reverse_base != expected_reverse // affine.multiplier:
                raise AssertionError((word, reverse_base))
            if not 0 <= lift < 3 ** (18 + 17 * word[0]):
                raise AssertionError((word, lift, endpoint_modulus))

    # A separate breadth-first run checked all 2**20 words.  Keep the routine
    # regression light while checking the same no-zero phenomenon through 12.
    for length in range(1, 13):
        for word in product((9, 10), repeat=length):
            lift = equality_b_endpoint_prepend_lift(
                word[1:],
                word[0],
            )[0]
            if lift == 0:
                raise AssertionError(("zero endpoint lift", word))


def verify_equality_b_periodic_zero_chain_obstruction() -> None:
    """Audit the exact obstruction to an eventually periodic zero chain.

    For a period word with F(Y)=(A*Y+C)/M, realization of k complete
    repetitions forces

        M**k | (A-M)*Y + C.

    Infinite repetition therefore forces the real fixed point
    -C/(A-M).  If A>M that point is negative, while if A<M the repeated
    coefficient (A/M)**k tends to zero and violates permanent coefficient
    safety.  The inverse closed form also gives a finite positivity horizon
    for every expanding period read toward the old side.
    """
    sample_words = (
        (9,),
        (10,),
        (9, 9, 10),
        (9, 10, 10),
    )
    saw_expanding = False
    saw_contracting = False
    for word in sample_words:
        affine = equality_b_return_word_affine(word)
        multiplier = affine.multiplier
        modulus = affine.modulus
        constant = affine.constant
        if constant <= 0 or multiplier == modulus:
            raise AssertionError((word, affine))

        fixed_point = Fraction(-constant, multiplier - modulus)
        for repetitions in range(1, 6):
            repeated_word = word * repetitions
            start = equality_b_return_cylinder_data(repeated_word)[5]
            defect = (multiplier - modulus) * start + constant
            if defect % modulus**repetitions:
                raise AssertionError(
                    (word, repetitions, start, defect, modulus)
                )

            direct = Fraction(start)
            for _ in range(repetitions):
                direct = Fraction(modulus * direct - constant, multiplier)
            closed = equality_b_inverse_word_iterate(
                word,
                start,
                repetitions,
            )
            if direct != closed:
                raise AssertionError((word, repetitions, direct, closed))

        if multiplier > modulus:
            saw_expanding = True
            if fixed_point >= 0:
                raise AssertionError((word, fixed_point))
            if not Fraction(modulus, multiplier) < 1:
                raise AssertionError((word, affine))

            # Exact arithmetic witnesses that a positive endpoint has only
            # finitely many positive predecessors under this fixed period.
            horizon = 1
            endpoint = EQUALITY_B_POSTRETURN_MINIMUM
            while equality_b_inverse_word_iterate(
                word,
                endpoint,
                horizon,
            ) > 0:
                horizon *= 2
                if horizon > 1 << 16:
                    raise AssertionError((word, "inverse horizon", horizon))
        else:
            saw_contracting = True
            if fixed_point <= 0:
                raise AssertionError((word, fixed_point))
            coefficient = Fraction(multiplier, modulus)
            if not 0 < coefficient < 1:
                raise AssertionError((word, coefficient))

    if not saw_expanding or not saw_contracting:
        raise AssertionError("both periodic-tail cases must be exercised")


def verify_equality_b_inverse_chain_energy() -> None:
    """Audit the nonperiodic inverse-chain energy identity exactly."""
    sample_prepend_words = (
        (9,),
        (10,),
        (9, 10, 9, 10),
        (10, 9, 10, 10, 9),
        (9, 9, 10, 9, 10, 10, 9),
    )
    eta = Fraction(EQUALITY_ZERO_COORDINATE_INCREMENT, 2**28)
    for prepended in sample_prepend_words:
        chronological = tuple(reversed(prepended))
        old_value = equality_b_return_cylinder_data(chronological)[5]
        endpoint = old_value
        for expected_run in chronological:
            step = equality_b_return_step(endpoint)
            if step is None or step[0] != expected_run:
                raise AssertionError(
                    (prepended, old_value, expected_run, endpoint, step)
                )
            endpoint = step[1]

        recovered, coefficient, weighted_sum = (
            equality_b_inverse_chain_energy(prepended, endpoint)
        )
        if recovered != old_value or recovered.denominator != 1:
            raise AssertionError(
                (prepended, old_value, endpoint, recovered)
            )
        if weighted_sum >= Fraction(endpoint, 1) / eta:
            raise AssertionError(
                (prepended, endpoint, weighted_sum, eta)
            )

        expected_coefficient = Fraction(
            3
            ** (
                18 * len(prepended)
                + 17 * sum(prepended)
            ),
            2
            ** (
                28 * len(prepended)
                + 27 * sum(prepended)
            ),
        )
        if coefficient != expected_coefficient:
            raise AssertionError(
                (prepended, coefficient, expected_coefficient)
            )


def verify_equality_b_zero_predecessor_nesting() -> None:
    """Audit the exact 10-to-9 nesting and universal terminal alternative.

    For a fixed suffix, the prepend digits for runs 9 and 10 are reductions
    of the same 3-adic number modulo 3**171 and 3**188.  Hence

        d_10 = d_9 + 3**171*q,  0 <= q < 3**17.

    In particular, a zero 10-prepend implies a zero 9-prepend, and the 9
    predecessor is smaller.  More strongly, whenever an endpoint has a true
    run-10 predecessor, its alternative run-9 predecessor is divisible by
    3**17.  Since the additive constant is nonzero modulo 3, that alternative
    has v3(2**28*Y-K)=0 and can never have any older B predecessor.  Thus the
    nesting is universally one level deep, not a branching source.
    """
    from itertools import product

    short_modulus = 3**171
    long_modulus = 3**188
    for suffix_length in range(0, 8):
        for suffix in product((9, 10), repeat=suffix_length):
            digit_nine, endpoint_nine, predecessor_nine = (
                equality_b_endpoint_prepend_lift(suffix, 9)
            )
            digit_ten, endpoint_ten, predecessor_ten = (
                equality_b_endpoint_prepend_lift(suffix, 10)
            )
            if digit_ten % short_modulus != digit_nine:
                raise AssertionError(
                    (suffix, digit_nine, digit_ten)
                )
            quotient = (digit_ten - digit_nine) // short_modulus
            if not 0 <= quotient < 3**17:
                raise AssertionError((suffix, quotient))
            if endpoint_ten < endpoint_nine:
                raise AssertionError(
                    (suffix, endpoint_nine, endpoint_ten)
                )
            if digit_ten == 0:
                if digit_nine != 0:
                    raise AssertionError((suffix, digit_nine, digit_ten))
                if not predecessor_nine < predecessor_ten:
                    raise AssertionError(
                        (suffix, predecessor_nine, predecessor_ten)
                    )

    # Exercise the universal terminal-alternative identity on several exact
    # finite cylinders ending in a run 10.
    for word in ((10,), (9, 10), (10, 9, 10), (9, 10, 10, 9, 10)):
        start = equality_b_return_cylinder_data(word)[5]
        states = [start]
        current = start
        for expected_run in word:
            step = equality_b_return_step(current)
            if step is None or step[0] != expected_run:
                raise AssertionError((word, current, step))
            current = step[1]
            states.append(current)
        endpoint = states[-1]
        actual_ten = states[-2]
        predecessor_nine = equality_b_inverse_predecessor(endpoint, 9)
        predecessor_ten = equality_b_inverse_predecessor(endpoint, 10)
        if predecessor_ten != actual_ten:
            raise AssertionError((word, endpoint, predecessor_ten, actual_ten))
        if predecessor_nine is None or not predecessor_nine < predecessor_ten:
            raise AssertionError(
                (word, endpoint, predecessor_nine, predecessor_ten)
            )
        if predecessor_ten * 3**17 != predecessor_nine * 2**27:
            raise AssertionError((word, predecessor_nine, predecessor_ten))
        alternative_defect = (
            2**28 * predecessor_nine
            - EQUALITY_ZERO_COORDINATE_INCREMENT
        )
        if v3(alternative_defect) != 0:
            raise AssertionError((word, predecessor_nine))
        if any(
            equality_b_inverse_predecessor(predecessor_nine, a_run)
            is not None
            for a_run in range(13)
        ):
            raise AssertionError(("unexpected continuation", word, predecessor_nine))

    if long_modulus != short_modulus * 3**17:
        raise AssertionError((short_modulus, long_modulus))

    finite_counterexample = (
        equality_b_endpoint_coordinate_monotonicity_counterexample(8)
    )
    if finite_counterexample is not None:
        raise AssertionError(finite_counterexample)


def verify_equality_b_endpoint_monotonicity_failure() -> None:
    """Verify the first saved 29-run endpoint-coordinate decrease.

    A meet-in-the-middle scan exhausts all 2**28 pairs around the central
    coordinate using ``equality_b_endpoint_middle_monotonicity_counterexample``.
    The full scan is intentionally not part of every regression run; this
    routine independently certifies its exact output by direct affine/CRT
    evaluation.
    """
    bits_nine = "01000100100100000111111100010"
    bits_ten = "01000100100100100111111100010"
    word_nine = tuple(9 + int(bit) for bit in bits_nine)
    word_ten = tuple(9 + int(bit) for bit in bits_ten)
    if (
        len(word_nine) != 29
        or word_nine[:14] != word_ten[:14]
        or word_nine[15:] != word_ten[15:]
        or word_nine[14] != 9
        or word_ten[14] != 10
    ):
        raise AssertionError((word_nine, word_ten))

    endpoint_nine, modulus_nine = (
        equality_b_return_word_endpoint_class(word_nine)
    )
    endpoint_ten, modulus_ten = (
        equality_b_return_word_endpoint_class(word_ten)
    )
    if not endpoint_ten < endpoint_nine:
        raise AssertionError((endpoint_nine, endpoint_ten))
    if modulus_ten != 3**17 * modulus_nine:
        raise AssertionError((modulus_nine, modulus_ten))
    if not endpoint_ten < modulus_nine:
        raise AssertionError((endpoint_ten, modulus_nine))
    if (
        endpoint_nine.bit_length(),
        endpoint_ten.bit_length(),
        (endpoint_nine - endpoint_ten).bit_length(),
    ) != (8_182, 8_181, 8_181):
        raise AssertionError(
            (endpoint_nine, endpoint_ten, endpoint_nine - endpoint_ten)
        )

    if equality_b_endpoint_descent_counterexample(8) is not None:
        raise AssertionError("unexpected short endpoint local minimum")
    if equality_b_adjacent_ten_descent_counterexample(8) is not None:
        raise AssertionError("unexpected short adjacent-ten obstruction")
    descending_positions = tuple(
        position
        for position, a_run in enumerate(word_ten)
        if a_run == 10
        and equality_b_return_word_endpoint_class(
            word_ten[:position] + (9,) + word_ten[position + 1 :]
        )[0]
        < endpoint_ten
    )
    if descending_positions != (17, 18):
        raise AssertionError(descending_positions)

    adjacent_bits = "110001000010101111110100110010"
    adjacent_word = tuple(9 + int(bit) for bit in adjacent_bits)
    adjacent_endpoint = equality_b_return_word_endpoint_class(
        adjacent_word
    )[0]
    adjacent_alternatives = tuple(
        equality_b_return_word_endpoint_class(
            adjacent_word[:position]
            + (9,)
            + adjacent_word[position + 1 :]
        )[0]
        for position in (14, 15)
    )
    if (
        len(adjacent_word) != 30
        or adjacent_word[14:16] != (10, 10)
        or not all(
            adjacent_endpoint < alternative
            for alternative in adjacent_alternatives
        )
        or (
            adjacent_endpoint.bit_length(),
            adjacent_alternatives[0].bit_length(),
            adjacent_alternatives[1].bit_length(),
        )
        != (8_506, 8_508, 8_508)
    ):
        raise AssertionError(
            (adjacent_word, adjacent_endpoint, adjacent_alternatives)
        )
    if equality_b_adjacent_ten_middle_counterexample(3) is not None:
        raise AssertionError("unexpected short central adjacent obstruction")

    # The adjacent-pair conjecture fails, but this certificate is not a local
    # minimum of the whole Boolean cube: greedy lowering still reaches all 9.
    greedy_word = adjacent_word
    greedy_steps = 0
    while 10 in greedy_word:
        greedy_endpoint = equality_b_return_word_endpoint_class(
            greedy_word
        )[0]
        lower_neighbors = []
        for position, a_run in enumerate(greedy_word):
            if a_run != 10:
                continue
            neighbor = (
                greedy_word[:position]
                + (9,)
                + greedy_word[position + 1 :]
            )
            neighbor_endpoint = equality_b_return_word_endpoint_class(
                neighbor
            )[0]
            if neighbor_endpoint < greedy_endpoint:
                lower_neighbors.append((neighbor_endpoint, neighbor))
        if not lower_neighbors:
            raise AssertionError(("unexpected local minimum", greedy_word))
        _, greedy_word = min(lower_neighbors)
        greedy_steps += 1
    if greedy_steps != 15 or greedy_word != (9,) * 30:
        raise AssertionError((greedy_steps, greedy_word))

    # Keep a cheap proof that the interval screen agrees with direct search
    # on a small complete pair space.  The saved half-length-14 result above
    # is the certificate for the expensive 2**28 scan.
    if equality_b_endpoint_middle_monotonicity_counterexample(4) is not None:
        raise AssertionError("unexpected short middle-coordinate decrease")

    # Cross-check the grouped endpoint minimizer against direct enumeration
    # on small lengths.  The same exact routine was run at length 29, where
    # it checked all 2**29 words and still returned the all-nine word even
    # though the coordinatewise monotonicity certificate above fails.
    from itertools import product

    for length in range(1, 9):
        grouped_by_tens = (
            equality_b_binary_endpoint_minima_by_ten_count(length)
        )
        direct_by_tens = tuple(
            min(
                (
                    equality_b_return_word_endpoint_class(word)[0],
                    word,
                )
                for word in product((9, 10), repeat=length)
                if word.count(10) == ten_count
            )
            for ten_count in range(length + 1)
        )
        grouped = min(grouped_by_tens)
        direct = min(direct_by_tens)
        if (
            grouped_by_tens != direct_by_tens
            or grouped != direct
            or grouped[1] != (9,) * length
        ):
            raise AssertionError(
                (length, grouped_by_tens, direct_by_tens)
            )
    all_nine_29 = equality_b_return_word_endpoint_class((9,) * 29)[0]
    if all_nine_29.bit_length() != 7_856:
        raise AssertionError(all_nine_29)


def verify_equality_b_return_run_reduction() -> None:
    """Audit the countable common-additive B-return alphabet."""
    increment = EQUALITY_ZERO_COORDINATE_INCREMENT
    common_additive = Fraction(increment, 2**28)
    for a_run in range(33):
        affine = equality_b_return_run_affine(a_run)
        if Fraction(affine.constant, affine.modulus) != common_additive:
            raise AssertionError((a_run, affine))

        # Compose B -> A**a_run -> B directly in the two-rule normal form.
        multiplier = 1
        modulus = 1
        constant = 0
        current_power = 18
        for _ in range(a_run):
            multiplier *= 3**current_power
            constant *= 3**current_power
            modulus *= 2**27
            current_power = 17
        constant = 3**current_power * constant + increment * modulus
        multiplier *= 3**current_power
        modulus *= 2**28
        if affine != BranchAffine(modulus, multiplier, constant):
            raise AssertionError((a_run, affine, modulus, multiplier, constant))

        run_residue, run_modulus = equality_b_return_run_domain(a_run)
        if run_modulus != affine.modulus:
            raise AssertionError((a_run, run_modulus, affine.modulus))
        if v2(run_residue) != 27 * a_run:
            raise AssertionError((a_run, v2(run_residue)))
        b_offset = EQUALITY_ZERO_COORDINATE_OFFSETS["B"]
        coordinate_modulus = EQUALITY_ZERO_COORDINATE_MODULUS
        first_y = least_positive_coprime_crt(
            run_residue,
            run_modulus,
            b_offset,
            coordinate_modulus,
        )
        for lift in range(3):
            y = first_y + run_modulus * coordinate_modulus * lift
            step = equality_b_return_step(y)
            if step is None or step[0] != a_run:
                raise AssertionError((a_run, y, step))
            if step[1] % coordinate_modulus != b_offset:
                raise AssertionError((a_run, y, step))

    expansive_nine = equality_b_return_run_affine(9)
    contractive_ten = equality_b_return_run_affine(10)
    if expansive_nine.multiplier <= expansive_nine.modulus:
        raise AssertionError(expansive_nine)
    if contractive_ten.multiplier >= contractive_ten.modulus:
        raise AssertionError(contractive_ten)
    fixed_ceiling_ten = Fraction(
        contractive_ten.constant,
        contractive_ten.modulus - contractive_ten.multiplier,
    )
    if fixed_ceiling_ten >= EQUALITY_ZERO_COORDINATE_OFFSETS["B"]:
        raise AssertionError(fixed_ceiling_ten)


def verify_equality_b_return_dual_valuation() -> None:
    """Audit the dual 2-adic/3-adic coding of a surviving B return."""
    coordinate_modulus = EQUALITY_ZERO_COORDINATE_MODULUS
    b_offset = EQUALITY_ZERO_COORDINATE_OFFSETS["B"]
    increment = EQUALITY_ZERO_COORDINATE_INCREMENT
    if v3(coordinate_modulus) != 1 or b_offset % 3 != 1:
        raise AssertionError((coordinate_modulus, b_offset))

    ternary_modulus = 3**18
    ternary_residue = (
        increment * pow(2**28, -1, ternary_modulus)
    ) % ternary_modulus
    post_residue, post_modulus = least_positive_compatible_crt(
        b_offset,
        coordinate_modulus,
        ternary_residue,
        ternary_modulus,
    )
    if (
        post_residue != EQUALITY_B_POSTRETURN_CRT_RESIDUE
        or post_modulus != EQUALITY_B_POSTRETURN_CRT_MODULUS
    ):
        raise AssertionError((post_residue, post_modulus))

    # The three lifts modulo 3*post_modulus make the base-3 quotient after
    # removing 3**18 equal to 2, 1, 0 respectively.  A zero-A run has odd
    # quotient 1 mod 3; every positive A-run has at least 17 extra factors 3.
    quotient_classes = tuple(
        (
            (2**28 * (post_residue + lift * post_modulus) - increment)
            // ternary_modulus
        )
        % 3
        for lift in range(3)
    )
    if quotient_classes != (2, 1, 0):
        raise AssertionError(quotient_classes)

    for a_run in range(33):
        run_residue, run_modulus = equality_b_return_run_domain(a_run)
        first_y = least_positive_coprime_crt(
            run_residue,
            run_modulus,
            b_offset,
            coordinate_modulus,
        )
        for lift in range(3):
            y = first_y + run_modulus * coordinate_modulus * lift
            step = equality_b_return_step(y)
            if step is None or step[0] != a_run:
                raise AssertionError((a_run, y, step))
            next_y = step[1]
            odd_part = y // 2 ** (27 * a_run)
            delta = 2**28 * next_y - increment
            if odd_part % 3 == 0:
                raise AssertionError((a_run, odd_part))
            if v3(delta) != 18 + 17 * a_run:
                raise AssertionError((a_run, v3(delta)))
            if delta // 3 ** (18 + 17 * a_run) != odd_part:
                raise AssertionError((a_run, y, next_y))
            if next_y % coordinate_modulus != b_offset:
                raise AssertionError((a_run, next_y))
            if next_y % post_modulus != post_residue:
                raise AssertionError((a_run, next_y, post_residue))
            expected_lift = 1 if a_run == 0 else 2
            if next_y % (3 * post_modulus) != (
                post_residue + expected_lift * post_modulus
            ):
                raise AssertionError((a_run, next_y, expected_lift))

    zero_run_start = least_positive_coprime_crt(
        *equality_b_return_run_domain(0),
        b_offset,
        coordinate_modulus,
    )
    zero_run_step = equality_b_return_step(zero_run_start)
    if (
        zero_run_step is None
        or zero_run_step[1] != EQUALITY_B_POSTRETURN_MINIMUM
    ):
        raise AssertionError((zero_run_start, zero_run_step))


def equality_b_odd_core_minimum(a_run: int) -> int:
    """Return the least positive odd core allowed after a preceding return."""
    if a_run < 0:
        raise ValueError("a_run must be nonnegative")
    modulus = 3**18
    residue = (
        EQUALITY_ZERO_COORDINATE_INCREMENT
        * pow(2 ** (28 + 27 * a_run), -1, modulus)
    ) % modulus
    return residue if residue % 2 else residue + modulus


def verify_equality_b_odd_core_recurrence() -> None:
    """Audit the exact odd-core shells and tiny multiplicative correction."""
    ternary_modulus = 3**18
    group_order = 2 * 3**17
    if pow(2, group_order, ternary_modulus) != 1:
        raise AssertionError("2 must be a unit modulo 3**18")
    if (
        pow(2, group_order // 2, ternary_modulus) == 1
        or pow(2, group_order // 3, ternary_modulus) == 1
    ):
        raise AssertionError("2 must generate the units modulo 3**18")
    orbit_period = group_order // gcd(group_order, 27)
    if orbit_period != EQUALITY_B_ODD_CORE_PERIOD:
        raise AssertionError(orbit_period)

    increment = EQUALITY_ZERO_COORDINATE_INCREMENT
    inverse_base = pow(increment, -1, ternary_modulus)

    def lies_in_run_coset(odd_core: int) -> bool:
        ratio = (
            odd_core * 2**28 * inverse_base
        ) % ternary_modulus
        return pow(ratio, orbit_period, ternary_modulus) == 1

    for odd_core in range(1, EQUALITY_B_ODD_CORE_MINIMUM, 2):
        if lies_in_run_coset(odd_core):
            raise AssertionError(("smaller odd core", odd_core))
    if not lies_in_run_coset(EQUALITY_B_ODD_CORE_MINIMUM):
        raise AssertionError(EQUALITY_B_ODD_CORE_MINIMUM)
    if (
        equality_b_odd_core_minimum(EQUALITY_B_ODD_CORE_MINIMUM_RUN)
        != EQUALITY_B_ODD_CORE_MINIMUM
    ):
        raise AssertionError(EQUALITY_B_ODD_CORE_MINIMUM_RUN)
    if (
        equality_b_odd_core_minimum(0)
        != EQUALITY_B_ZERO_RUN_ODD_CORE_MINIMUM
    ):
        raise AssertionError(equality_b_odd_core_minimum(0))
    if (
        3**17 * EQUALITY_B_ODD_CORE_MINIMUM
        <= EQUALITY_B_ZERO_RUN_ODD_CORE_MINIMUM
    ):
        raise AssertionError("the relative correction maximum is not r=0")

    relative_increment_bound = Fraction(
        increment,
        3**18 * EQUALITY_B_ZERO_RUN_ODD_CORE_MINIMUM,
    )
    if relative_increment_bound >= Fraction(11, 10**13):
        raise AssertionError(relative_increment_bound)

    # Check the adjacent-core recurrence and the exact multiplicative product
    # on several finite cylinders, including both sides of the r=9/10 split.
    for word in [
        (0, 1, 2),
        (9, 10, 0),
        (10, 9, 11, 1),
        (15, 0, 10, 3),
    ]:
        current = equality_b_return_cylinder_data(word)[5]
        initial = current
        coefficient_product = Fraction(1)
        correction_product = Fraction(1)
        for index, expected_run in enumerate(word):
            step = equality_b_return_step(current)
            if step is None or step[0] != expected_run:
                raise AssertionError((word, index, current, step))
            odd_core = current // 2 ** (27 * expected_run)
            next_y = step[1]
            coefficient_product *= Fraction(
                3 ** (18 + 17 * expected_run),
                2 ** (28 + 27 * expected_run),
            )
            correction = Fraction(
                increment,
                3 ** (18 + 17 * expected_run) * odd_core,
            )
            correction_product *= 1 + correction
            if index:
                if odd_core < EQUALITY_B_ODD_CORE_MINIMUM:
                    raise AssertionError((word, index, odd_core))
                if (
                    odd_core
                    % ternary_modulus
                    != equality_b_odd_core_minimum(expected_run)
                    % ternary_modulus
                ):
                    raise AssertionError((word, index, odd_core))
            if index + 1 < len(word):
                next_run = word[index + 1]
                next_core = next_y // 2 ** (27 * next_run)
                if (
                    2 ** (28 + 27 * next_run) * next_core
                    != 3 ** (18 + 17 * expected_run) * odd_core
                    + increment
                ):
                    raise AssertionError(
                        (word, index, odd_core, next_core)
                    )
            current = next_y
        if Fraction(current, initial) != (
            coefficient_product * correction_product
        ):
            raise AssertionError(
                (word, initial, current, coefficient_product, correction_product)
            )


def verify_equality_b_return_finite_word_cylinders() -> None:
    """Audit that every finite run word has one nonempty 2-adic cylinder."""
    words: list[tuple[int, ...]] = []
    frontier = [()]
    for _ in range(4):
        frontier = [prefix + (a_run,) for prefix in frontier for a_run in range(4)]
        words.extend(frontier)
    words.extend(
        [
            (9, 10),
            (10, 9),
            (0, 12, 1),
            (15, 0, 10, 3),
        ]
    )
    b_offset = EQUALITY_ZERO_COORDINATE_OFFSETS["B"]
    coordinate_modulus = EQUALITY_ZERO_COORDINATE_MODULUS
    for word in words:
        residue, modulus = equality_b_return_word_domain(word)
        expected_power = sum(28 + 27 * a_run for a_run in word)
        if modulus != 2**expected_power:
            raise AssertionError((word, modulus, expected_power))
        start = least_positive_coprime_crt(
            residue,
            modulus,
            b_offset,
            coordinate_modulus,
        )
        current = start
        for expected_run in word:
            step = equality_b_return_step(current)
            if step is None or step[0] != expected_run:
                raise AssertionError((word, start, expected_run, current, step))
            current = step[1]
        affine = equality_b_return_word_affine(word)
        if affine.multiplier != 3 ** (
            18 * len(word) + 17 * sum(word)
        ):
            raise AssertionError((word, affine.multiplier))
        if affine.modulus != 2 ** (
            28 * len(word) + 27 * sum(word)
        ):
            raise AssertionError((word, affine.modulus))
        if (
            affine.multiplier * start + affine.constant
        ) // affine.modulus != current:
            raise AssertionError((word, start, current, affine))

    coordinate_modulus = EQUALITY_ZERO_COORDINATE_MODULUS
    for word in [(), *words]:
        old_data = equality_b_return_cylinder_data(word)
        old_modulus = old_data[1]
        old_start = old_data[5]
        old_quotient = old_data[6]
        for next_run in range(6):
            digit, lift, new_start, new_quotient = (
                equality_b_return_extension_lift(word, next_run)
            )
            direct_data = equality_b_return_cylinder_data(
                word + (next_run,)
            )
            if new_start != direct_data[5] or new_quotient != direct_data[6]:
                raise AssertionError(
                    (word, next_run, new_start, new_quotient, direct_data)
                )
            next_modulus = 2 ** (28 + 27 * next_run)
            if not 0 <= lift < next_modulus:
                raise AssertionError((word, next_run, lift))
            if new_start != (
                old_start + old_modulus * coordinate_modulus * lift
            ):
                raise AssertionError((word, next_run, new_start, lift))
            if digit + next_modulus * new_quotient != (
                old_quotient + coordinate_modulus * lift
            ):
                raise AssertionError(
                    (word, next_run, digit, lift, new_quotient)
                )
            if (lift == 0) != (digit == old_quotient):
                raise AssertionError(
                    (word, next_run, digit, lift, old_quotient)
                )
            if lift == 0 and new_quotient != 0:
                raise AssertionError((word, next_run, new_quotient))

    balanced_runs = equality_b_balanced_greedy_runs(500)
    if (balanced_runs.count(9), balanced_runs.count(10)) != (244, 256):
        raise AssertionError("unexpected balanced-word counts")
    balanced_scan = equality_b_balanced_greedy_lift_scan(500)
    if (
        balanced_scan[0]
        or balanced_scan[4] != 142_412
        or balanced_scan[5] != 142_432
    ):
        raise AssertionError(balanced_scan)


def unique_gap_from_endpoint_class(
    start: int,
    endpoint_residue: int,
    endpoint_modulus: int,
    gap_limit: int,
) -> int | None:
    """Return the sole 0<=k<gap_limit in an endpoint class, if it exists.

    Uniqueness requires gap_limit<=endpoint_modulus.  None means that the
    class misses the permitted half-open gap interval.
    """
    if start < 0 or endpoint_modulus < 1 or gap_limit < 0:
        raise ValueError("invalid endpoint-gap parameters")
    if gap_limit > endpoint_modulus:
        raise ValueError("the endpoint class need not be unique")
    gap = (endpoint_residue - start) % endpoint_modulus
    return gap if gap < gap_limit else None


def repeated_word_residue(word: WordAffine, repetitions: int) -> int:
    """Least nonnegative start that repeats an admissible word m times."""
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    difference = word.multiplier - word.modulus
    modulus = word.modulus**repetitions
    return (-word.constant * pow(difference, -1, modulus)) % modulus


def word_repetition_lower_bound(
    word: WordAffine, repetitions: int
) -> int | None:
    """Lower-bound starts repeating a word, or flag its integral fixed point."""
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    difference = word.multiplier - word.modulus
    if (-word.constant) % difference == 0:
        fixed_point = (-word.constant) // difference
        if fixed_point >= 0:
            return None
    numerator = word.modulus**repetitions - abs(word.constant)
    return max(0, ceil_div(numerator, abs(difference)))


def repeated_branch_residue(branch: Branch, repetitions: int) -> int:
    """Least nonnegative start that follows the same branch repeatedly.

    If F(s)=(P*s+c)/M and D=P-M, then repeating this branch m times is
    equivalent to D*s+c == 0 (mod M**m).  D is odd, hence invertible.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    affine = branch_affine(branch)
    word = WordAffine(
        branch.residue,
        affine.modulus,
        affine.multiplier,
        affine.constant,
        branch.base_output,
    )
    return repeated_word_residue(word, repetitions)


def repetition_lower_bound(branch: Branch, repetitions: int) -> int | None:
    """A rigorous lower bound for starts repeating a branch.

    None means the affine branch has a nonnegative integral fixed point,
    which repeats forever.  Otherwise |(P-M)s+c| is a nonzero multiple of
    M**m, giving the returned bound.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    affine = branch_affine(branch)
    word = WordAffine(
        branch.residue,
        affine.modulus,
        affine.multiplier,
        affine.constant,
        branch.base_output,
    )
    return word_repetition_lower_bound(word, repetitions)


@lru_cache(maxsize=None)
def branches_through(max_steps: int) -> tuple[Branch, ...]:
    """Enumerate every first-return branch of length at most max_steps."""
    result: list[Branch] = []
    if max_steps >= 2:
        result.append(Branch(0, 2, 1, 0, "s=0 mod 4"))
    if max_steps >= 4:
        result.append(Branch(6, 4, 1, 1, "s=6 mod 16"))

    for delta in (0, 2, 4):
        first_h = 0 if delta == 4 else 1
        for h in range(first_h, max_steps + 1):
            steps = delta + h + 2
            if steps > max_steps:
                break
            for e in (0, 1):
                residue, _ = long_branch_residue(delta, h, e)
                data = first_return_formula(residue)
                result.append(
                    Branch(
                        residue,
                        steps,
                        h + e,
                        data.next_s,
                        f"delta={delta},h={h},e={e}",
                    )
                )
    return tuple(result)


def ceil_div(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError("b must be positive")
    return -((-a) // b)


def extend_cylinder(
    state: CylinderState, branch: Branch, start_bound: int
) -> CylinderState | None:
    """Intersect one cylinder with a chosen next-return branch exactly."""
    branch_modulus = 2**branch.steps
    inverse = pow(
        pow(3, state.total_odd_steps, branch_modulus), -1, branch_modulus
    )
    z_residue = (
        (branch.residue - state.current_base) * inverse
    ) % branch_modulus

    z_low = max(0, ceil_div(state.z_low - z_residue, branch_modulus))
    z_high = (state.z_high - z_residue) // branch_modulus
    if z_low > z_high:
        return None

    start_residue = (
        state.start_residue + 2**state.total_steps * z_residue
    )
    total_steps = state.total_steps + branch.steps
    total_odd_steps = state.total_odd_steps + branch.odd_steps

    branch_input = (
        state.current_base + 3**state.total_odd_steps * z_residue
    )
    if (branch_input - branch.residue) % branch_modulus:
        raise AssertionError((state, branch, branch_input))
    current_base = (
        branch.base_output
        + 3**branch.odd_steps
        * ((branch_input - branch.residue) // branch_modulus)
    )

    # New-return survival inequality:
    # current_base + 3**A*z >= start_residue + 2**Q*z.
    constant = current_base - start_residue
    coefficient = 3**total_odd_steps - 2**total_steps
    if coefficient > 0:
        z_low = max(z_low, ceil_div(-constant, coefficient))
    elif coefficient < 0:
        z_high = min(z_high, constant // (-coefficient))
    else:
        raise AssertionError("positive powers of 2 and 3 unexpectedly matched")

    z_high = min(
        z_high, (start_bound - start_residue) // 2**total_steps
    )
    if z_low > z_high:
        return None
    return CylinderState(
        start_residue,
        total_steps,
        total_odd_steps,
        current_base,
        z_low,
        z_high,
    )


def state_dominates(a: CylinderState, b: CylinderState) -> bool:
    """Whether state a makes the whole of state b irrelevant to future minima.

    The test is sound only for states at the same return depth.  It requires
    every current marker represented by b to occur in a as well, reached from
    an origin no larger than b's corresponding origin.
    """
    if a.total_odd_steps > b.total_odd_steps:
        return False
    power_a = 3**a.total_odd_steps
    base_difference = b.current_base - a.current_base
    if base_difference % power_a:
        return False

    offset = base_difference // power_a
    scale = 3 ** (b.total_odd_steps - a.total_odd_steps)
    mapped_low = offset + scale * b.z_low
    mapped_high = offset + scale * b.z_high
    if mapped_low < a.z_low or mapped_high > a.z_high:
        return False

    def origin_difference(z_b: int) -> int:
        z_a = offset + scale * z_b
        origin_a = a.start_residue + 2**a.total_steps * z_a
        origin_b = b.start_residue + 2**b.total_steps * z_b
        return origin_a - origin_b

    return (
        origin_difference(b.z_low) <= 0
        and origin_difference(b.z_high) <= 0
    )


def cylinder_minima(
    start_bound: int, returns: int
) -> list[tuple[int, int, int, int]]:
    """Exact bounded survivor search using congruence cylinders.

    Each result is (return_count, state_count, minimum_start, maximum_modulus_bits).
    """
    if start_bound < 1 or returns < 1:
        raise ValueError("start_bound and returns must be positive")
    states = [CylinderState(0, 0, 0, 0, 1, start_bound)]
    result: list[tuple[int, int, int, int]] = []

    for return_count in range(1, returns + 1):
        next_states: dict[tuple[int, ...], CylinderState] = {}
        for state in states:
            bounded_high = min(
                state.z_high,
                (start_bound - state.start_residue) // 2**state.total_steps,
            )
            if bounded_high < state.z_low:
                continue
            maximum_current = (
                state.current_base
                + 3**state.total_odd_steps * bounded_high
            )
            maximum_return_steps = 2 + (3 * maximum_current + 2).bit_length() - 1
            for branch in branches_through(maximum_return_steps):
                extended = extend_cylinder(state, branch, start_bound)
                if extended is None:
                    continue
                key = (
                    extended.start_residue,
                    extended.total_steps,
                    extended.total_odd_steps,
                    extended.current_base,
                    extended.z_low,
                    extended.z_high,
                )
                next_states[key] = extended
        states = list(next_states.values())
        if not states:
            break
        minimum_start = min(
            state.start_residue + 2**state.total_steps * state.z_low
            for state in states
        )
        result.append(
            (
                return_count,
                len(states),
                minimum_start,
                max(state.total_steps for state in states),
            )
        )
    return result


def first_return_raw(s: int) -> ReturnData:
    """Compute the next 2 mod 9 marker by literal Collatz iteration."""
    if s < 0:
        raise ValueError("s must be nonnegative")
    x = 9 * s + 2
    steps = 0
    odd_steps = 0
    while True:
        if x % 2:
            odd_steps += 1
        x = collatz_step(x)
        steps += 1
        if x % 9 == 2:
            return ReturnData((x - 2) // 9, steps, odd_steps, "raw")


def first_return_formula(s: int) -> ReturnData:
    """Compute the exact first-return map using its five residue families."""
    if s < 0:
        raise ValueError("s must be nonnegative")

    if s % 2 == 1:
        delta = 0
        z = 9 * s + 2
        h = v2(z + 1)
        branch = f"delta=0,h={h}"
    elif s % 4 == 0:
        return ReturnData(3 * (s // 4), 2, 1, "s=0 mod 4")
    elif s % 8 == 2:
        delta = 2
        z = (9 * s + 2) // 4
        h = v2(z + 1)
        branch = f"delta=2,h={h}"
    elif s % 16 == 6:
        return ReturnData(3 * ((s - 6) // 16) + 1, 4, 1, "s=6 mod 16")
    else:
        # The remaining even residue family is s = 14 mod 16.
        delta = 4
        z = (9 * s + 2) // 16
        h = v2(z + 1)
        branch = f"delta=4,h={h}"

    d = 3**h * ((z + 1) // 2**h)
    e = ((d - 1) // 2) % 2
    next_s = (3**e * d - 9) // 36
    return ReturnData(next_s, delta + h + 2, h + e, f"{branch},e={e}")


def branch_for_value(s: int) -> Branch:
    """Return the complete first-return branch cylinder containing s."""
    data = first_return_formula(s)
    modulus = 2**data.steps
    residue = s % modulus
    base = first_return_formula(residue)
    if (
        base.steps != data.steps
        or base.odd_steps != data.odd_steps
        or base.branch != data.branch
    ):
        raise AssertionError((s, residue, data, base))
    return Branch(
        residue,
        data.steps,
        data.odd_steps,
        base.next_s,
        data.branch,
    )


def return_prefixes_raw(s: int, returns: int) -> list[PrefixData]:
    """Trace cumulative raw data at each of the requested marker returns."""
    if s < 0 or returns < 0:
        raise ValueError("s and returns must be nonnegative")
    x = 9 * s + 2
    total_steps = 0
    total_odd_steps = 0
    result: list[PrefixData] = []
    while len(result) < returns:
        if x % 2:
            total_odd_steps += 1
        x = collatz_step(x)
        total_steps += 1
        if x % 9 == 2:
            result.append(PrefixData((x - 2) // 9, total_steps, total_odd_steps))
    return result


def first_descent_time(s: int, max_returns: int = 100_000) -> int:
    """Least i >= 1 with F^i(s) < s."""
    if s <= 0:
        raise ValueError("s must be positive")
    x = s
    for i in range(1, max_returns + 1):
        x = first_return_formula(x).next_s
        if x < s:
            return i
    raise RuntimeError(f"no descent found for s={s} within {max_returns} returns")


def verify_formula(limit: int) -> None:
    """Exhaustively compare the formula with literal iteration for 0 <= s <= limit."""
    for s in range(limit + 1):
        formula = first_return_formula(s)
        raw = first_return_raw(s)
        if (
            formula.next_s != raw.next_s
            or formula.steps != raw.steps
            or formula.odd_steps != raw.odd_steps
        ):
            raise AssertionError((s, formula, raw))


def verify_integer_offset_recurrence(limit: int) -> None:
    """Check X'=3**a*(X+eta)/2**g and g=v2(X+eta)."""
    for s in range(limit + 1):
        data = first_return_formula(s)
        branch = Branch(0, data.steps, data.odd_steps, 0, data.branch)
        eta = branch_integer_offset(branch)
        x = 12 * s + 3
        next_x = 12 * data.next_s + 3
        if v2(x + eta) != data.steps:
            raise AssertionError((s, data, eta, v2(x + eta)))
        if next_x * 2**data.steps != 3**data.odd_steps * (x + eta):
            raise AssertionError((s, data, eta, x, next_x))


def verify_branch_residues(max_h: int) -> None:
    """Check the parametric residue formula for all long branches up to max_h."""
    for delta in (0, 2, 4):
        first_h = 0 if delta == 4 else 1
        for h in range(first_h, max_h + 1):
            for e in (0, 1):
                r, g = long_branch_residue(delta, h, e)
                data = first_return_formula(r)
                expected = f"delta={delta},h={h},e={e}"
                if data.steps != g or data.branch != expected:
                    raise AssertionError((delta, h, e, r, data, expected))


def verify_shifted_branch_identity(max_steps: int) -> None:
    """Verify F(s)+1/4 = lambda*(s+a_delta) on every listed branch."""
    for branch in branches_through(max_steps):
        delta = branch_offset_class(branch)
        affine = branch_affine(branch)
        scale = Fraction(affine.multiplier, affine.modulus)
        offset = Fraction(2**delta + 2, 9)
        left = Fraction(branch.base_output, 1) + Fraction(1, 4)
        right = scale * (Fraction(branch.residue, 1) + offset)
        if left != right:
            raise AssertionError((branch, delta, left, right))


def verify_optimal_constant_shift(max_steps: int) -> None:
    """Audit the exact minimax constant shift on all enumerated branches."""
    branches = branches_through(max_steps)
    active_labels = {
        "delta=4,h=7,e=1",
        "delta=4,h=8,e=1",
    }
    seen_active: set[str] = set()
    for branch in branches:
        error = shifted_error_per_step(branch, OPTIMAL_SHIFT)
        if error > OPTIMAL_SHIFT_ERROR:
            raise AssertionError((branch, error, OPTIMAL_SHIFT_ERROR))
        if branch.label in active_labels:
            if error != OPTIMAL_SHIFT_ERROR:
                raise AssertionError((branch, error, OPTIMAL_SHIFT_ERROR))
            seen_active.add(branch.label)
    if seen_active != active_labels:
        raise AssertionError((seen_active, active_labels))

    # One active line increases with q and the other decreases.  Their exact
    # intersection is therefore a lower bound for every possible constant
    # shift; the preceding audit proves that the bound is attained.
    by_label = {branch.label: branch for branch in branches}
    left = by_label["delta=4,h=7,e=1"]
    right = by_label["delta=4,h=8,e=1"]
    for epsilon in (Fraction(1, 10**6), Fraction(1, 10**9)):
        below = OPTIMAL_SHIFT - epsilon
        above = OPTIMAL_SHIFT + epsilon
        if shifted_error_per_step(left, below) >= OPTIMAL_SHIFT_ERROR:
            raise AssertionError(("left slope", epsilon))
        if shifted_error_per_step(right, below) <= OPTIMAL_SHIFT_ERROR:
            raise AssertionError(("right slope", epsilon))
        if shifted_error_per_step(left, above) <= OPTIMAL_SHIFT_ERROR:
            raise AssertionError(("left slope", epsilon))
        if shifted_error_per_step(right, above) >= OPTIMAL_SHIFT_ERROR:
            raise AssertionError(("right slope", epsilon))


def verify_contraction_fixed_ceilings() -> None:
    """Check all 34 contracting branches and their largest fixed ceiling."""
    contracting: list[tuple[Fraction, Branch]] = []
    for branch in branches_through(20):
        ceiling = contraction_fixed_ceiling(branch)
        if ceiling is not None:
            contracting.append((ceiling, branch))
    if len(contracting) != 34:
        raise AssertionError(len(contracting))
    maximum, branch = max(contracting, key=lambda item: item[0])
    if maximum != MAX_CONTRACTION_FIXED_CEILING:
        raise AssertionError((maximum, branch))
    if branch.label != "delta=4,h=10,e=0":
        raise AssertionError((maximum, branch))
    if max(2**item.steps for _, item in contracting) != MAX_CONTRACTION_MODULUS:
        raise AssertionError("unexpected maximum contracting-branch modulus")
    if FIRST_CROSSING_LIFT_GAP_FACTOR != 7 * MAX_CONTRACTION_MODULUS // 4:
        raise AssertionError(FIRST_CROSSING_LIFT_GAP_FACTOR)


def verify_contraction_endpoint_classes() -> None:
    """Check the exact endpoint residue class of every contraction branch."""
    contracting = [
        branch
        for branch in branches_through(20)
        if contraction_fixed_ceiling(branch) is not None
    ]
    if len(contracting) != 34:
        raise AssertionError(len(contracting))
    classes: list[tuple[int, int, str]] = []
    for branch in contracting:
        endpoint_residue, endpoint_modulus = contraction_endpoint_class(branch)
        classes.append((endpoint_residue, endpoint_modulus, branch.label))
        eta = branch_integer_offset(branch)
        for lift in range(4):
            start = branch.residue + 2**branch.steps * lift
            endpoint = branch.base_output + 3**branch.odd_steps * lift
            start_x = 12 * start + 3
            endpoint_x = 12 * endpoint + 3
            if (
                3**branch.odd_steps * (start_x + eta)
                != 2**branch.steps * endpoint_x
            ):
                raise AssertionError((branch, lift, start, endpoint))
            if endpoint % endpoint_modulus != endpoint_residue:
                raise AssertionError((branch, lift, endpoint))
    if max(modulus for _, modulus, _ in classes) != 3**10:
        raise AssertionError("unexpected endpoint-class modulus")


def verify_offset_per_step_bound() -> None:
    """Check eta <= (7/2)g for every return-branch family."""
    minimum_steps = {0: 2, 2: 4, 4: 6}
    for delta, steps in minimum_steps.items():
        eta = {0: 1, 2: 5, 4: 21}[delta]
        if Fraction(eta, steps) > MAX_OFFSET_PER_STEP:
            raise AssertionError((delta, eta, steps))
    ratios = [
        Fraction(branch_integer_offset(branch), branch.steps)
        for branch in branches_through(64)
    ]
    if max(ratios) != MAX_OFFSET_PER_STEP:
        raise AssertionError(max(ratios))


def amortized_branch_cost(branch: Branch) -> Fraction:
    """Boundary cost for the first-crossing compensation potential."""
    inverse_scale = Fraction(2**branch.steps, 3**branch.odd_steps)
    eta = branch_integer_offset(branch)
    potential = AMORTIZED_POTENTIAL
    if inverse_scale <= 1:
        numerator = eta - potential * (1 - inverse_scale)
    else:
        numerator = (
            Fraction(eta, 1) / inverse_scale
            + potential * (1 - Fraction(1, 1) / inverse_scale)
        )
    return numerator / branch.steps


def amortized_pair_cost(first: Branch, second: Branch) -> Fraction:
    """Boundary compensation cost for two consecutive return branches."""
    first_scale = Fraction(2**first.steps, 3**first.odd_steps)
    second_scale = Fraction(2**second.steps, 3**second.odd_steps)
    pair_scale = first_scale * second_scale
    scale_cap = min(
        Fraction(1),
        Fraction(1, 1) / first_scale,
        Fraction(1, 1) / pair_scale,
    )
    effective_offset = (
        branch_integer_offset(first)
        + branch_integer_offset(second) * first_scale
    )
    adjusted = effective_offset - PAIR_AMORTIZED_POTENTIAL * (
        1 - pair_scale
    )
    if adjusted <= 0:
        return Fraction(0)
    return scale_cap * adjusted / (first.steps + second.steps)


def verify_amortized_compensation_bound() -> None:
    """Audit the exact minimax potential behind the improved J/Q bound.

    The 34 inverse-contracting branches are finite and have at most 16
    shortcut steps.  Expanding branches through 14 steps are checked exactly.
    Every remaining expanding branch has eta<=21 and at least 15 steps, so its
    cost is at most 21/15, already below the claimed rate.  This covers the
    complete infinite branch alphabet.
    """
    branches = branches_through(64)
    contracting = [
        branch
        for branch in branches
        if Fraction(2**branch.steps, 3**branch.odd_steps) > 1
    ]
    if len(contracting) != 34 or max(branch.steps for branch in contracting) != 16:
        raise AssertionError("unexpected contraction-branch classification")

    finite_check = [
        branch
        for branch in branches
        if Fraction(2**branch.steps, 3**branch.odd_steps) > 1
        or branch.steps <= 14
    ]
    costs = [(amortized_branch_cost(branch), branch) for branch in finite_check]
    maximum = max(cost for cost, _ in costs)
    if maximum != AMORTIZED_COMPENSATION_RATE:
        raise AssertionError((maximum, AMORTIZED_COMPENSATION_RATE))
    active = {
        branch.label
        for cost, branch in costs
        if cost == AMORTIZED_COMPENSATION_RATE
    }
    if active != {"s=6 mod 16", "delta=4,h=8,e=1"}:
        raise AssertionError(active)
    if Fraction(21, 15) >= AMORTIZED_COMPENSATION_RATE:
        raise AssertionError("the expanding-tail estimate is not strict")
    if (
        16 * AMORTIZED_COMPENSATION_RATE - AMORTIZED_POTENTIAL
        != MAX_FINAL_CROSSING_EXCESS
    ):
        raise AssertionError("unexpected final-crossing excess")

    # Independently sum the telescoping inequalities over every first-crossing
    # prefix through Q=19.  The branchwise proof above is unbounded; this finite
    # audit checks the indexing and final-branch algebra in the implementation.
    alphabet = branches_through(19)
    visited = 0
    crossings = 0

    def visit(state: DriftState, total_steps: int) -> None:
        nonlocal visited
        nonlocal crossings
        if state.compensation > (
            AMORTIZED_COMPENSATION_RATE * total_steps
            + AMORTIZED_POTENTIAL * (1 - state.inverse_scale)
        ):
            raise AssertionError((state, total_steps))
        for branch in alphabet:
            new_total_steps = total_steps + branch.steps
            if new_total_steps > 19:
                continue
            visited += 1
            extended = extend_drift(state, branch)
            if extended.inverse_scale > 1:
                crossings += 1
                exact_final_bound = (
                    AMORTIZED_COMPENSATION_RATE * new_total_steps
                    + (
                        AMORTIZED_COMPENSATION_RATE * branch.steps
                        - AMORTIZED_POTENTIAL
                    )
                    * (extended.inverse_scale - 1)
                )
                if extended.compensation > exact_final_bound:
                    raise AssertionError((extended, branch, new_total_steps))
            else:
                visit(extended, new_total_steps)

    visit(DriftState(Fraction(1), Fraction(0)), 0)
    if (visited, crossings) != (20_527, 5_538):
        raise AssertionError((visited, crossings))


def verify_pair_amortized_compensation_bound() -> None:
    """Audit the sharper two-return-block compensation potential."""
    finite_branches = branches_through(31)
    costs = [
        (amortized_pair_cost(first, second), first, second)
        for first in finite_branches
        for second in finite_branches
    ]
    maximum = max(cost for cost, _, _ in costs)
    if maximum != PAIR_AMORTIZED_COMPENSATION_RATE:
        raise AssertionError((maximum, PAIR_AMORTIZED_COMPENSATION_RATE))
    active = {
        (first.label, second.label)
        for cost, first, second in costs
        if cost == PAIR_AMORTIZED_COMPENSATION_RATE
    }
    expected_active = {
        ("delta=4,h=7,e=1", "delta=4,h=8,e=1"),
        ("delta=4,h=8,e=1", "delta=4,h=8,e=1"),
    }
    if active != expected_active:
        raise AssertionError(active)

    # If either branch has at least 32 steps, both intermediate H-values are
    # at most one and the potential-adjusted block numerator is bounded by
    # 42+abs(beta).  The other branch has at least two steps.
    tail_bound = (42 - PAIR_AMORTIZED_POTENTIAL) / 34
    if tail_bound >= PAIR_AMORTIZED_COMPENSATION_RATE:
        raise AssertionError((tail_bound, PAIR_AMORTIZED_COMPENSATION_RATE))

    all_branches = branches_through(64)
    contracting = [
        branch
        for branch in all_branches
        if Fraction(2**branch.steps, 3**branch.odd_steps) > 1
    ]
    final_pairs: list[tuple[int, Branch, Branch]] = []
    for first in all_branches:
        first_scale = Fraction(2**first.steps, 3**first.odd_steps)
        for second in contracting:
            second_scale = Fraction(2**second.steps, 3**second.odd_steps)
            if first_scale * second_scale > 1:
                final_pairs.append((first.steps + second.steps, first, second))
    maximum_final_steps = max(total for total, _, _ in final_pairs)
    if maximum_final_steps != 32:
        raise AssertionError(maximum_final_steps)
    if (
        32 * PAIR_AMORTIZED_COMPENSATION_RATE
        - PAIR_AMORTIZED_POTENTIAL
        != PAIR_FINAL_CROSSING_EXCESS
    ):
        raise AssertionError("unexpected pair final-crossing excess")
    if (
        21
        - PAIR_AMORTIZED_POTENTIAL
        - 2 * PAIR_AMORTIZED_COMPENSATION_RATE
        != PAIR_ODD_PREFIX_ALLOWANCE
    ):
        raise AssertionError("unexpected odd-prefix allowance")

    marker_x_boundary = Fraction(4 * COLLATZ_VERIFIED_LIMIT + 1, 3)
    candidate_rate = (
        PAIR_AMORTIZED_COMPENSATION_RATE
        + PAIR_ODD_PREFIX_ALLOWANCE
        / COUNTEREXAMPLE_CROSSING_Q_LOWER_BOUND
    ) / (1 - PAIR_FINAL_CROSSING_EXCESS / marker_x_boundary)
    if candidate_rate >= COUNTEREXAMPLE_PAIR_RATE_BOUND:
        raise AssertionError((candidate_rate, COUNTEREXAMPLE_PAIR_RATE_BOUND))

    # Directly audit the telescoping and parity bookkeeping on every prefix
    # through Q=19.  The proof itself is the branch-pair inequality above.
    alphabet = branches_through(19)
    visited = 0
    crossings = 0

    def visit(state: DriftState, total_steps: int, returns: int) -> None:
        nonlocal visited
        nonlocal crossings
        if returns % 2 == 0 and state.compensation > (
            PAIR_AMORTIZED_COMPENSATION_RATE * total_steps
            + PAIR_AMORTIZED_POTENTIAL * (1 - state.inverse_scale)
        ):
            raise AssertionError((state, total_steps, returns))
        for branch in alphabet:
            new_total_steps = total_steps + branch.steps
            if new_total_steps > 19:
                continue
            visited += 1
            extended = extend_drift(state, branch)
            new_returns = returns + 1
            if extended.inverse_scale > 1:
                crossings += 1
                if new_returns >= 2:
                    allowance = (
                        0
                        if new_returns % 2 == 0
                        else PAIR_ODD_PREFIX_ALLOWANCE
                    )
                    crossing_bound = (
                        PAIR_AMORTIZED_COMPENSATION_RATE * new_total_steps
                        + allowance
                        + PAIR_FINAL_CROSSING_EXCESS
                        * (extended.inverse_scale - 1)
                    )
                    if extended.compensation > crossing_bound:
                        raise AssertionError(
                            (extended, branch, new_total_steps, new_returns)
                        )
            else:
                visit(extended, new_total_steps, new_returns)

    visit(DriftState(Fraction(1), Fraction(0)), 0, 0)
    if (visited, crossings) != (20_527, 5_538):
        raise AssertionError((visited, crossings))


def scan_pair_extremal_alphabet(
    max_returns: int,
) -> tuple[tuple[int, int, int, tuple[str, ...]], ...]:
    """Exhaust words over the two branches active in the pair potential.

    Each returned row is
    (word_length, least_positive_cylinder_start, zero_lifts,
    first_two_zero_words).
    A zero lift means that appending the next active branch did not raise the
    least positive cylinder representative.  This is exploratory finite data,
    not an infinite-word theorem.
    """
    if max_returns < 1:
        raise ValueError("max_returns must be positive")
    by_label = {branch.label: branch for branch in branches_through(20)}
    choices = (
        (0, "C", by_label["delta=4,h=7,e=1"]),
        (1, "E", by_label["delta=4,h=8,e=1"]),
    )
    states: list[tuple[int, int, int, int, int]] = [(0, 1, 1, 0, 0)]
    result: list[tuple[int, int, int, tuple[str, ...]]] = []
    for depth in range(1, max_returns + 1):
        extended_states: list[tuple[int, int, int, int, int]] = []
        minimum_start: int | None = None
        zero_lifts = 0
        first_zero_bits: list[int] = []
        for residue, modulus, multiplier, output, word_bits in states:
            for bit, _, branch in choices:
                branch_modulus = 2**branch.steps
                lift = (
                    (branch.residue - output)
                    * pow(multiplier, -1, branch_modulus)
                ) % branch_modulus
                branch_input = output + multiplier * lift
                next_output = (
                    branch.base_output
                    + 3**branch.odd_steps
                    * ((branch_input - branch.residue) // branch_modulus)
                )
                next_residue = residue + modulus * lift
                next_modulus = modulus * branch_modulus
                next_multiplier = multiplier * 3**branch.odd_steps
                next_bits = (word_bits << 1) | bit
                extended_states.append(
                    (
                        next_residue,
                        next_modulus,
                        next_multiplier,
                        next_output,
                        next_bits,
                    )
                )
                floor = next_residue if next_residue else next_modulus
                minimum_start = (
                    floor if minimum_start is None else min(minimum_start, floor)
                )
                if lift == 0:
                    zero_lifts += 1
                    if len(first_zero_bits) < 2:
                        first_zero_bits.append(next_bits)
        first_zero_words = tuple(
            "".join(
                "E" if (bits >> shift) & 1 else "C"
                for shift in range(depth - 1, -1, -1)
            )
            for bits in first_zero_bits
        )
        if minimum_start is None:
            raise AssertionError("the active alphabet unexpectedly became empty")
        result.append((depth, minimum_start, zero_lifts, first_zero_words))
        states = extended_states
    return tuple(result)


def verify_pair_extremal_alphabet_scan() -> None:
    """Reproduce the first obstruction to per-branch floor growth."""
    rows = scan_pair_extremal_alphabet(18)
    first_zero = next((row for row in rows if row[2]), None)
    if first_zero != (
        13,
        5_511_785_790_157_049_927_910_557_918_050_151_672_633_146_945_534,
        2,
        ("CEEEECCEEECCE", "EEEEECCEEECCE"),
    ):
        raise AssertionError(first_zero)
    if rows[-1][1] != (
        28_380_554_761_173_284_440_698_187_341_740_045_267_274_577_007_486_145_425_716_136_298_494
    ):
        raise AssertionError(rows[-1])


def scan_nonfalling_equality_futures(
    max_blocks: int,
) -> tuple[
    tuple[tuple[int, int, str, int, int], ...],
    Fraction,
]:
    """Scan equality futures that never fall below their first q-boundary.

    A row is
    (block_count, minimum_q, word, admissible_words, zero_parent_lifts).
    The scan keeps coefficient-nondecreasing prefixes.  A prefix whose
    coefficient first falls below one can survive only below its affine fixed
    ceiling C/(M-P).  The implementation verifies before pruning that every
    such ceiling is smaller than the least positive equality-boundary input.
    """
    if max_blocks < 1:
        raise ValueError("max_blocks must be positive")
    by_label = {branch.label: branch for branch in branches_through(20)}
    branch_c = by_label["delta=4,h=7,e=1"]
    branch_e = by_label["delta=4,h=8,e=1"]
    blocks = (
        compose_branch_word((branch_c, branch_e)),
        compose_branch_word((branch_e, branch_e)),
    )
    q_data = (
        (17, 27, 252_469),
        (18, 28, 504_938),
    )
    minimum_boundary_input = min(
        input_base
        for input_base, _, _ in EQUALITY_BOUNDARY_DATA.values()
    )
    # residue, modulus, multiplier, output, q-additive numerator, word bits
    states: list[tuple[int, int, int, int, int, int]] = [
        (0, 1, 1, 0, 0, 0)
    ]
    maximum_crossing_ceiling = Fraction(0)
    result: list[tuple[int, int, str, int, int]] = []
    for depth in range(1, max_blocks + 1):
        extended_states: list[tuple[int, int, int, int, int, int]] = []
        for (
            residue,
            modulus,
            multiplier,
            output,
            q_constant,
            word_bits,
        ) in states:
            for bit, block in enumerate(blocks):
                odd_steps, steps, additive = q_data[bit]
                lift = (
                    (block.start_residue - output)
                    * pow(multiplier, -1, block.modulus)
                ) % block.modulus
                block_input = output + multiplier * lift
                next_output = (
                    block.base_output
                    + block.multiplier
                    * ((block_input - block.start_residue) // block.modulus)
                )
                next_residue = residue + modulus * lift
                next_modulus = modulus * block.modulus
                next_multiplier = multiplier * block.multiplier
                next_q_constant = (
                    3**odd_steps * q_constant + additive * modulus
                )
                next_bits = (word_bits << 1) | bit
                if next_multiplier < next_modulus:
                    ceiling = Fraction(
                        next_q_constant,
                        next_modulus - next_multiplier,
                    )
                    maximum_crossing_ceiling = max(
                        maximum_crossing_ceiling,
                        ceiling,
                    )
                    if ceiling >= minimum_boundary_input:
                        raise AssertionError(
                            "a coefficient crossing can no longer be pruned "
                            f"at depth {depth}: {ceiling}"
                        )
                    continue
                extended_states.append(
                    (
                        next_residue,
                        next_modulus,
                        next_multiplier,
                        next_output,
                        next_q_constant,
                        next_bits,
                    )
                )
        states = extended_states
        best: tuple[int, int] | None = None
        zero_parent_lifts = 0
        for (
            residue,
            modulus,
            multiplier,
            output,
            _,
            word_bits,
        ) in states:
            endpoint_lift = (
                (-2 - output) * pow(multiplier, -1, 2**11)
            ) % 2**11
            start_q = (
                residue + modulus * endpoint_lift + 2
            ) // 2**11
            candidate = (start_q, word_bits)
            if best is None or candidate < best:
                best = candidate
            if depth > 1:
                last_bit = word_bits & 1
                parent_modulus = modulus // 2 ** (27 + last_bit)
                zero_parent_lifts += start_q <= parent_modulus
        if best is None:
            raise AssertionError("the nonfalling equality language became empty")

        def decode(bits: int) -> str:
            return "".join(
                "B" if (bits >> shift) & 1 else "A"
                for shift in range(depth - 1, -1, -1)
            )

        result.append(
            (
                depth,
                best[0],
                decode(best[1]),
                len(states),
                zero_parent_lifts,
            )
        )
    return tuple(result), maximum_crossing_ceiling


def verify_nonfalling_equality_futures() -> None:
    """Audit the direct one-sided equality obstruction through 20 blocks."""
    rows, maximum_crossing_ceiling = scan_nonfalling_equality_futures(20)
    if rows[0] != (1, 49_390_822, "B", 1, 0):
        raise AssertionError(rows[0])
    if rows[9] != (
        10,
        216_008_625_918_849_067_553_594_736_579_138_251_095_584_626_012_767_705_536_252_791_256_362_085_086_504_166,
        "BABAAABAAB",
        512,
        0,
    ):
        raise AssertionError(rows[9])
    if rows[-1] != (
        20,
        EQUALITY_DPLUS_20_MINIMUM,
        "BABAAAAAABBBAABAAAAA",
        523_776,
        0,
    ):
        raise AssertionError(rows[-1])
    expected_ceiling = Fraction(
        1_250_585_630_249_154_132_313_603_549_366_655_781_441_789_660_814_030_012_301_899_512_344_618_190_274_715_807_814_326,
        1_351_344_793_527_445_918_433_074_075_340_834_231_189_996_630_767_025_278_980_119_926_561_649_547_599_202_014_178_169,
    )
    if maximum_crossing_ceiling != expected_ceiling:
        raise AssertionError(maximum_crossing_ceiling)
    if any(row[4] for row in rows):
        raise AssertionError(rows)
    if rows[-1][1] <= 2**528 or rows[-1][1] >= 2**529:
        raise AssertionError(rows[-1][1].bit_length())
    if any(
        rows[index][1] < rows[index - 1][1]
        for index in range(1, len(rows))
    ):
        raise AssertionError("the nonfalling minima must be nondecreasing")


def greedy_equality_first_crossings(
    max_blocks: int,
) -> tuple[int, int, int, Fraction]:
    """Maximize the first-crossing ceiling with one greedy equality word.

    For fixed A/B counts the total multiplier is fixed.  Since A and B have
    the same normalized additive term, replacing a safe adjacent BA by AB
    strictly increases the final additive term.  Repeating this exchange
    shows that the maximum first-crossing ceiling is attained by the word
    that chooses A whenever its coefficient remains at least one and chooses
    B otherwise.  The returned tuple is
    (crossing_attempts, ceiling_records, maximizing_step, maximum_ceiling).
    """
    if max_blocks < 1:
        raise ValueError("max_blocks must be positive")
    a_multiplier = 3**17
    a_modulus = 2**27
    a_additive = 252_469
    b_multiplier = 3**18
    b_modulus = 2**28
    b_additive = 504_938
    multiplier = 1
    modulus = 1
    additive = 0
    crossing_attempts = 0
    ceiling_records = 0
    maximizing_step = 0
    maximum_ceiling = Fraction(0)
    for step in range(1, max_blocks + 1):
        attempted_multiplier = multiplier * a_multiplier
        attempted_modulus = modulus * a_modulus
        attempted_additive = (
            a_multiplier * additive + a_additive * modulus
        )
        if attempted_multiplier < attempted_modulus:
            crossing_attempts += 1
            ceiling = Fraction(
                attempted_additive,
                attempted_modulus - attempted_multiplier,
            )
            if ceiling > maximum_ceiling:
                maximum_ceiling = ceiling
                maximizing_step = step
                ceiling_records += 1
            chosen_multiplier = b_multiplier
            chosen_modulus = b_modulus
            chosen_additive = b_additive
        else:
            chosen_multiplier = a_multiplier
            chosen_modulus = a_modulus
            chosen_additive = a_additive
        additive = (
            chosen_multiplier * additive + chosen_additive * modulus
        )
        multiplier *= chosen_multiplier
        modulus *= chosen_modulus
        if multiplier < modulus:
            raise AssertionError(("the greedy prefix crossed", step))
    return (
        crossing_attempts,
        ceiling_records,
        maximizing_step,
        maximum_ceiling,
    )


def verify_greedy_equality_first_crossings() -> None:
    """Audit the maximal first coefficient crossing through 7,000 blocks."""
    attempts, records, step, ceiling = greedy_equality_first_crossings(7_000)
    if (attempts, records, step) != (666, 23, 6_466):
        raise AssertionError((attempts, records, step))
    if not Fraction(249_000) < ceiling < Fraction(250_000):
        raise AssertionError(float(ceiling))
    if (
        ceiling.numerator.bit_length(),
        ceiling.denominator.bit_length(),
    ) != (175_201, 175_183):
        raise AssertionError(
            (
                ceiling.numerator.bit_length(),
                ceiling.denominator.bit_length(),
            )
        )
    if ceiling >= min(
        input_base
        for input_base, _, _ in EQUALITY_BOUNDARY_DATA.values()
    ):
        raise AssertionError("a first crossing could survive at the boundary")


def natural_log_atanh_bounds(
    value: int,
    terms: int,
) -> tuple[Fraction, Fraction]:
    """Return rigorous rational lower and upper bounds for log(value).

    For z=(value-1)/(value+1),

        log(value) = 2 * sum(z**(2*j+1)/(2*j+1), j>=0).

    The omitted positive tail is bounded by replacing every later
    denominator by the first omitted one.  The routine is intentionally
    elementary so the large Farey certificate below needs no floating-point
    or external numerical library.
    """
    if value <= 1:
        raise ValueError("value must exceed one")
    if terms < 1:
        raise ValueError("terms must be positive")
    z = Fraction(value - 1, value + 1)
    z_squared = z * z
    term = z
    partial = Fraction(0)
    for index in range(terms):
        partial += term / (2 * index + 1)
        term *= z_squared
    lower = 2 * partial
    tail_upper = 2 * term / ((2 * terms + 1) * (1 - z_squared))
    return lower, lower + tail_upper


def equality_first_crossing_farey_barrier(
) -> tuple[int, Fraction, Fraction]:
    """Certify a huge finite barrier for the first equality crossing.

    Put

        theta = (27*log(2)-17*log(3)) / (log(3)-log(2)).

    The stored p/q < theta < r/s are Farey neighbours.  Consequently every
    lower rational k/n with n < s satisfies

        n*theta-k >= q*theta-p.

    The greedy equality prefix has coefficient in [1, 3/2), and its common
    additive term is beta.  Hence a first-crossing ceiling at length n is
    less than (3/2)*beta*n/(1-exp(-delta)).  Exact logarithm bounds turn this
    into the returned rational ceiling bound for every n < s.
    """
    p = EQUALITY_THETA_LOWER_NUMERATOR
    q = EQUALITY_THETA_LOWER_DENOMINATOR
    r = EQUALITY_THETA_UPPER_NUMERATOR
    s = EQUALITY_THETA_UPPER_DENOMINATOR
    if r * q - p * s != 1:
        raise AssertionError("the theta certificate is not Farey adjacent")
    if not q < s:
        raise AssertionError("the lower certificate must have smaller denominator")

    log2_lower, log2_upper = natural_log_atanh_bounds(2, 320)
    log3_lower, log3_upper = natural_log_atanh_bounds(3, 320)
    lower_delta = (
        (27 * q + p) * log2_lower
        - (17 * q + p) * log3_upper
    )
    upper_delta = (
        (27 * s + r) * log2_upper
        - (17 * s + r) * log3_lower
    )
    if lower_delta <= 0:
        raise AssertionError("the alleged lower theta fraction is not lower")
    if upper_delta >= 0:
        raise AssertionError("the alleged upper theta fraction is not upper")

    beta = Fraction(252_469, 2**27)
    # 1-exp(-delta) >= delta/(1+delta), and n<s.
    ceiling_upper = (
        Fraction(3, 2)
        * beta
        * s
        * (1 + lower_delta)
        / lower_delta
    )
    return s, lower_delta, ceiling_upper


def verify_equality_first_crossing_farey_barrier() -> None:
    """Audit the D_plus(20) and Farey first-crossing bootstrap."""
    block_limit, _, ceiling_upper = equality_first_crossing_farey_barrier()
    if block_limit != (
        91_411_224_257_160_753_039_242_612_330_441_279_605_963_542_145_410_662_985_514_871_600_487_102_262_690_333
    ):
        raise AssertionError(block_limit)
    if not 2**524 < ceiling_upper < 2**525:
        raise AssertionError(ceiling_upper)
    if ceiling_upper >= EQUALITY_DPLUS_20_MINIMUM:
        raise AssertionError(
            "the certified crossing ceiling reaches the 20-block floor"
        )


def verify_first_safe_equality_zero_lift_certificate() -> None:
    """Verify the first zero lift found by the 27-block exhaustive audit.

    The companion GMP search exhausts all 67,043,008 coefficient-safe words
    of length 27.  This routine independently checks its unique zero-lift word
    with Python big integers, including every prefix coefficient and the fact
    that the realized integer leaves the equality language one block later.
    """
    word = "BABABABBABAAAAAABABBAAAABAA"
    residue = 0
    modulus = 1
    multiplier = 1
    output = 0
    parent_residue = 0
    lifts: list[int] = []
    for depth, label in enumerate(word, 1):
        input_base, input_power, output_power = EQUALITY_BOUNDARY_DATA[label]
        branch_modulus = 2**input_power
        lift = (
            (input_base - output)
            * pow(multiplier, -1, branch_modulus)
        ) % branch_modulus
        lifts.append(lift)
        if depth == len(word):
            parent_residue = residue
        branch_input = output + multiplier * lift
        if (branch_input - input_base) % branch_modulus:
            raise AssertionError((depth, label, branch_input))
        output = (
            EQUALITY_BOUNDARY_OUTPUT_BASE
            + 3**output_power
            * ((branch_input - input_base) // branch_modulus)
        )
        residue += modulus * lift
        modulus *= branch_modulus
        multiplier *= 3**output_power
        if multiplier < modulus:
            raise AssertionError(("unsafe coefficient prefix", depth))

    if any(lift == 0 for lift in lifts[:-1]) or lifts[-1] != 0:
        raise AssertionError(lifts)
    if residue != parent_residue:
        raise AssertionError("the final zero lift changed the representative")
    if (residue.bit_length(), modulus.bit_length()) != (712, 740):
        raise AssertionError((residue.bit_length(), modulus.bit_length()))
    if word.count("B") != 10:
        raise AssertionError(word)

    actual = residue
    realized_word = []
    for expected_label in word:
        step = equality_boundary_step(actual)
        if step is None:
            raise AssertionError(("certificate stopped early", realized_word))
        label, actual = step
        if label != expected_label:
            raise AssertionError((expected_label, label))
        realized_word.append(label)
    if actual != output:
        raise AssertionError((actual, output))
    if equality_boundary_step(actual) is not None:
        raise AssertionError("the isolated zero lift unexpectedly continues")


def scan_pair_equality_blocks(
    max_blocks: int,
) -> tuple[tuple[int, int, int], ...]:
    """Exhaust the exact equality language A=CE, B=EE by two-return blocks.

    Each row is (block_count, least_positive_cylinder_start, zero_lifts).
    Here a zero lift means that appending a complete equality block leaves the
    least positive representative unchanged.  The scan is finite evidence,
    not a theorem about arbitrary block count.
    """
    if max_blocks < 1:
        raise ValueError("max_blocks must be positive")
    by_label = {branch.label: branch for branch in branches_through(20)}
    branch_c = by_label["delta=4,h=7,e=1"]
    branch_e = by_label["delta=4,h=8,e=1"]
    blocks = (
        compose_branch_word((branch_c, branch_e)),
        compose_branch_word((branch_e, branch_e)),
    )
    states: list[tuple[int, int, int, int]] = [(0, 1, 1, 0)]
    result: list[tuple[int, int, int]] = []
    for depth in range(1, max_blocks + 1):
        extended_states: list[tuple[int, int, int, int]] = []
        minimum_start: int | None = None
        zero_lifts = 0
        for residue, modulus, multiplier, output in states:
            for block in blocks:
                lift = (
                    (block.start_residue - output)
                    * pow(multiplier, -1, block.modulus)
                ) % block.modulus
                block_input = output + multiplier * lift
                next_output = (
                    block.base_output
                    + block.multiplier
                    * ((block_input - block.start_residue) // block.modulus)
                )
                next_residue = residue + modulus * lift
                next_modulus = modulus * block.modulus
                next_multiplier = multiplier * block.multiplier
                extended_states.append(
                    (
                        next_residue,
                        next_modulus,
                        next_multiplier,
                        next_output,
                    )
                )
                floor = next_residue if next_residue else next_modulus
                minimum_start = (
                    floor if minimum_start is None else min(minimum_start, floor)
                )
                if lift == 0:
                    zero_lifts += 1
        if minimum_start is None:
            raise AssertionError("the equality-block language became empty")
        result.append((depth, minimum_start, zero_lifts))
        states = extended_states
    return tuple(result)


def verify_pair_equality_block_scan() -> None:
    """Audit the exact pair-potential equality blocks through length 20."""
    by_label = {branch.label: branch for branch in branches_through(20)}
    branch_c = by_label["delta=4,h=7,e=1"]
    branch_e = by_label["delta=4,h=8,e=1"]
    block_a = compose_branch_word((branch_c, branch_e))
    block_b = compose_branch_word((branch_e, branch_e))
    if block_a != WordAffine(
        62_572_542,
        2**27,
        3**17,
        506_901_382,
        60_205_376,
    ):
        raise AssertionError(block_a)
    if block_b != WordAffine(
        220_671_998,
        2**28,
        3**18,
        1_272_083_090,
        318_485_702,
    ):
        raise AssertionError(block_b)

    # On a continuing equality path write s=2048*q-2.  The two block maps are
    # (3**17*q+252469)/2**27 and (3**18*q+504938)/2**28.  Their integer outputs
    # have the same least 3-adic representative at the shared precision 3**17.
    endpoint_residue = 71_283_491
    if (
        252_469 * pow(2, -27, 3**17) % 3**17
        != endpoint_residue
        or 504_938 * pow(2, -28, 3**18) % 3**18
        != endpoint_residue
    ):
        raise AssertionError("unexpected equality-block endpoint class")

    # The B image is nested inside the A image.  If q_B is in the B input
    # cylinder, q_A=3*q_B/2 is in a one-third subcylinder of A and both have
    # exactly the same rational endpoint.
    for z in (0, 1, 17):
        q_b = 107_750 + 2**17 * z
        q_a = 3 * q_b // 2
        if q_a != 30_553 + 2**16 * (2 + 3 * z):
            raise AssertionError((z, q_a, q_b))
        endpoint_a = Fraction(3**17 * q_a + 252_469, 2**27)
        endpoint_b = Fraction(3**18 * q_b + 504_938, 2**28)
        if endpoint_a != endpoint_b:
            raise AssertionError((z, endpoint_a, endpoint_b))
        canonical_predecessor = (
            2**27 * endpoint_a - 252_469
        ) / 3**17
        if canonical_predecessor != q_a or 2 * q_a // 3 != q_b:
            raise AssertionError((z, canonical_predecessor, q_a, q_b))

    # At integer q-boundaries the same maps have a particularly simple
    # two-state form.  The future branch is unique by parity; the B
    # predecessor is nested inside A and exists only on one extra 3-adic
    # digit.
    for label, additive in (("A", 252_469), ("B", 504_938)):
        input_base, input_power, output_power = EQUALITY_BOUNDARY_DATA[label]
        denominator = 2**input_power
        for parameter in (0, 1, 17):
            q = input_base + denominator * parameter
            endpoint = (
                3**output_power * q + additive
            ) // denominator
            expected = (
                EQUALITY_BOUNDARY_OUTPUT_BASE
                + 3**output_power * parameter
            )
            if endpoint != expected:
                raise AssertionError((label, parameter, endpoint, expected))
            if equality_boundary_step(q) != (label, expected):
                raise AssertionError((label, parameter, q, expected))
            if (label, q) not in equality_boundary_predecessors(expected):
                raise AssertionError((label, parameter, q, expected))
    if equality_boundary_step(EQUALITY_BOUNDARY_OUTPUT_BASE) is not None:
        raise AssertionError("the common endpoint unexpectedly continues")
    expected_quotient_transitions = {
        ("A", "A"): (120_908_178, 27, 116_334_124, 3**17),
        ("A", "B"): (1_057_793, 28, 508_888, 3**17),
        ("B", "A"): (40_302_726, 27, 116_334_124, 3**18),
        ("B", "B"): (89_831_083, 28, 129_649_051, 3**18),
    }
    for transition, expected in expected_quotient_transitions.items():
        actual = equality_boundary_quotient_transition(*transition)
        if actual != expected:
            raise AssertionError((transition, actual, expected))

    # Peel off the shared endpoint class q=R+3**17*t.  One exact layer is
    # available, but the transformed outputs no longer share a 3**17 class.
    transformed_a = WordAffine(
        120_908_178,
        2**27,
        3**17,
        -2_802_742,
        116_334_124,
    )
    transformed_b = WordAffine(
        1_057_793,
        2**28,
        3**18,
        65_678_007,
        1_526_664,
    )
    if (
        transformed_a.base_output % 3**17
        == transformed_b.base_output % 3**17
    ):
        raise AssertionError("the common 3-adic class unexpectedly iterates")
    for block, transformed, additive in (
        (block_a, transformed_a, 252_469),
        (block_b, transformed_b, 504_938),
    ):
        for z in (0, 1):
            t = transformed.start_residue + transformed.modulus * z
            q = endpoint_residue + 3**17 * t
            numerator = block.multiplier * q + additive
            if numerator % block.modulus:
                raise AssertionError((block, transformed, z, numerator))
            q_next = numerator // block.modulus
            if (q_next - endpoint_residue) % 3**17:
                raise AssertionError((block, transformed, z, q_next))
            t_next = (q_next - endpoint_residue) // 3**17
            expected = transformed.base_output + transformed.multiplier * z
            if t_next != expected:
                raise AssertionError((block, transformed, z, t_next, expected))

    rows = scan_pair_equality_blocks(20)
    if any(zero_lifts for _, _, zero_lifts in rows):
        raise AssertionError(rows)
    if rows[0][1] != 62_572_542:
        raise AssertionError(rows[0])
    if rows[-1][1] != (
        134_558_738_382_407_139_351_071_208_867_023_088_790_138_614_493_276_357_499_074_149_704_028_143_643_378_997_908_053_137_859_719_648_758_091_729_324_666_287_029_476_154_374_484_071_162_215_135_262_741_165_164_542
    ):
        raise AssertionError(rows[-1])

    # The smallest positive complete-block lift through depth 20 is already
    # only 26.  Hence no proof may assume a large fractional lift; the useful
    # dichotomy is zero versus positive.
    near_zero_word = "ABBBBBBAABAABABBBAAA"

    def expand_blocks(word: str) -> tuple[Branch, ...]:
        expanded: list[Branch] = []
        for symbol in word:
            expanded.extend(
                (branch_c, branch_e) if symbol == "A" else (branch_e, branch_e)
            )
        return tuple(expanded)

    prefix = compose_branch_word(expand_blocks(near_zero_word[:-1]))
    final_block = block_a
    lift = (
        (final_block.start_residue - prefix.base_output)
        * pow(prefix.multiplier, -1, final_block.modulus)
    ) % final_block.modulus
    if lift != 26:
        raise AssertionError((near_zero_word, lift))
    full_word = compose_branch_word(expand_blocks(near_zero_word))
    if full_word.start_residue != prefix.start_residue + 26 * prefix.modulus:
        raise AssertionError((prefix, full_word))


def equality_two_sided_window_statistics(
    max_blocks: int,
) -> tuple[tuple[int, int, str, str, int], ...]:
    """Return exact statistics for equal past/future block windows.

    A row is (window_radius, minimum_q, past_word, future_word,
    zero_parent_lifts).  A zero parent lift means that the same least positive
    central q already realizes the window obtained by deleting the first past
    block and the last future block.
    """
    if max_blocks < 1:
        raise ValueError("max_blocks must be positive")
    by_label = {branch.label: branch for branch in branches_through(20)}
    branch_c = by_label["delta=4,h=7,e=1"]
    branch_e = by_label["delta=4,h=8,e=1"]
    blocks = (
        compose_branch_word((branch_c, branch_e)),
        compose_branch_word((branch_e, branch_e)),
    )
    states: list[tuple[int, int, int, int, int]] = [(0, 1, 1, 0, 0)]
    result: list[tuple[int, int, str, str, int]] = []
    for depth in range(1, max_blocks + 1):
        extended_states: list[tuple[int, int, int, int, int]] = []
        for residue, modulus, multiplier, output, word_bits in states:
            for bit, block in enumerate(blocks):
                lift = (
                    (block.start_residue - output)
                    * pow(multiplier, -1, block.modulus)
                ) % block.modulus
                block_input = output + multiplier * lift
                next_output = (
                    block.base_output
                    + block.multiplier
                    * ((block_input - block.start_residue) // block.modulus)
                )
                extended_states.append(
                    (
                        residue + modulus * lift,
                        modulus * block.modulus,
                        multiplier * block.multiplier,
                        next_output,
                        (word_bits << 1) | bit,
                    )
                )
        states = extended_states

        past_classes: list[tuple[int, int, int]] = []
        future_classes: list[tuple[int, int, int]] = []
        for residue, modulus, multiplier, output, word_bits in states:
            endpoint_lift = (
                (-2 - output) * pow(multiplier, -1, 2**11)
            ) % 2**11
            endpoint_q = (output + multiplier * endpoint_lift + 2) // 2**11
            if not 0 <= endpoint_q < multiplier:
                raise AssertionError((depth, output, multiplier, endpoint_q))
            if (residue + 2) % 2**11:
                raise AssertionError((depth, residue))
            past_classes.append((endpoint_q, multiplier, word_bits))
            future_classes.append(
                ((residue + 2) // 2**11, modulus // 2**11, word_bits)
            )

        multipliers = {multiplier for _, multiplier, _ in past_classes}
        future_moduli = {modulus for _, modulus, _ in future_classes}
        inverse = {
            (multiplier, modulus): pow(multiplier, -1, modulus)
            for multiplier in multipliers
            for modulus in future_moduli
        }
        best: tuple[int, int, int] | None = None
        zero_parent_lifts = 0
        for endpoint_q, multiplier, past_bits in past_classes:
            if depth > 1:
                first_past_bit = (past_bits >> (depth - 1)) & 1
                parent_endpoint_modulus = multiplier // 3 ** (
                    17 + first_past_bit
                )
            for start_q, modulus, future_bits in future_classes:
                central_q = endpoint_q + multiplier * (
                    (start_q - endpoint_q)
                    * inverse[multiplier, modulus]
                    % modulus
                )
                if central_q == 0:
                    central_q = multiplier * modulus
                candidate = (central_q, past_bits, future_bits)
                if best is None or candidate[0] < best[0]:
                    best = candidate
                if depth > 1:
                    last_future_bit = future_bits & 1
                    parent_start_modulus = modulus // 2 ** (
                        27 + last_future_bit
                    )
                    # The full central value already lies in the parent CRT
                    # class.  It equals that class's least positive member
                    # exactly when it does not exceed the parent product.
                    if central_q <= (
                        parent_endpoint_modulus * parent_start_modulus
                    ):
                        zero_parent_lifts += 1
        if best is None:
            raise AssertionError("the two-sided equality window became empty")

        def decode(bits: int) -> str:
            return "".join(
                "B" if (bits >> shift) & 1 else "A"
                for shift in range(depth - 1, -1, -1)
            )

        result.append(
            (
                depth,
                best[0],
                decode(best[1]),
                decode(best[2]),
                zero_parent_lifts,
            )
        )
    return tuple(result)


def equality_two_sided_window_minima(
    max_blocks: int,
) -> tuple[tuple[int, int, str, str], ...]:
    """Return the minimum rows, without the zero-lift audit column."""
    return tuple(
        (depth, minimum_q, past_word, future_word)
        for depth, minimum_q, past_word, future_word, _ in (
            equality_two_sided_window_statistics(max_blocks)
        )
    )


def verify_equality_two_sided_windows() -> None:
    """Audit the exact two-sided CRT minima through radius twelve."""
    statistics = equality_two_sided_window_statistics(12)
    rows = tuple(row[:4] for row in statistics)
    if rows[0] != (1, 1_190_356_165_862, "A", "B"):
        raise AssertionError(rows[0])
    if rows[9] != (
        10,
        150_789_188_672_021_649_749_441_897_237_208_048_062_252_758_534_437_875_424_633_164_330_439_653_637_559_205_353_430_733_719_738_689_633_133_106_600_630_132_099_545_979_054_601_471_655_670_543_547_861_411_046,
        "ABAABAAAAB",
        "BAAAAABAAB",
    ):
        raise AssertionError(rows[9])
    if rows[-1] != (
        12,
        47_515_163_326_811_464_774_225_756_384_401_171_601_542_144_664_181_249_651_095_807_022_071_819_338_178_708_984_599_804_417_652_146_893_134_103_993_679_788_421_538_000_178_329_337_223_491_916_007_599_239_038_782_565_707_858_011_119_166_240_796_079_961,
        "AAAAAAAABAAA",
        "ABAAABAABBAA",
    ):
        raise AssertionError(rows[-1])
    for depth, minimum_q, _, _ in rows:
        if minimum_q <= 2 ** (40 * depth):
            raise AssertionError((depth, minimum_q))
    if rows[-1][1] <= 2**623 or rows[-1][1] >= 2**624:
        raise AssertionError((rows[-1][1].bit_length(), rows[-1][1]))
    if any(
        rows[index][1] < rows[index - 1][1]
        for index in range(1, len(rows))
    ):
        raise AssertionError("the two-sided minima must be nondecreasing")
    if any(row[4] for row in statistics):
        raise AssertionError(statistics)

    by_label = {branch.label: branch for branch in branches_through(20)}
    branch_c = by_label["delta=4,h=7,e=1"]
    branch_e = by_label["delta=4,h=8,e=1"]
    block_branches = {"A": (branch_c, branch_e), "B": (branch_e, branch_e)}

    def words(depth: int) -> tuple[str, ...]:
        return tuple(
            "".join(
                "B" if (bits >> shift) & 1 else "A"
                for shift in range(depth - 1, -1, -1)
            )
            for bits in range(2**depth)
        )

    def q_classes(word: str) -> tuple[tuple[int, int], tuple[int, int]]:
        expanded = tuple(
            branch
            for symbol in word
            for branch in block_branches[symbol]
        )
        affine = compose_branch_word(expanded)
        endpoint_lift = (
            (-2 - affine.base_output)
            * pow(affine.multiplier, -1, 2**11)
        ) % 2**11
        endpoint = (
            affine.base_output
            + affine.multiplier * endpoint_lift
            + 2
        ) // 2**11
        start = (affine.start_residue + 2) // 2**11
        return (
            (endpoint, affine.multiplier),
            (start, affine.modulus // 2**11),
        )

    # Check the nested-CRT lift formula on every one-block refinement through
    # radius five.  No zero two-sided lift occurs in this finite range.
    zero_lifts = 0
    for depth in range(1, 6):
        old_classes = {word: q_classes(word) for word in words(depth)}
        new_classes = {
            word: q_classes(word) for word in words(depth + 1)
        }
        for past_word, (past_class, _) in old_classes.items():
            old_endpoint, old_endpoint_modulus = past_class
            for future_word, (_, future_class) in old_classes.items():
                old_start, old_start_modulus = future_class
                old_central = least_positive_coprime_crt(
                    old_endpoint,
                    old_endpoint_modulus,
                    old_start,
                    old_start_modulus,
                )
                for past_symbol in "AB":
                    new_endpoint, new_endpoint_modulus = new_classes[
                        past_symbol + past_word
                    ][0]
                    for future_symbol in "AB":
                        new_start, new_start_modulus = new_classes[
                            future_word + future_symbol
                        ][1]
                        new_central = least_positive_coprime_crt(
                            new_endpoint,
                            new_endpoint_modulus,
                            new_start,
                            new_start_modulus,
                        )
                        lift = two_sided_refinement_lift(
                            old_endpoint,
                            old_endpoint_modulus,
                            old_start,
                            old_start_modulus,
                            old_central,
                            new_endpoint,
                            new_endpoint_modulus,
                            new_start,
                            new_start_modulus,
                        )
                        expected = (
                            old_central
                            + old_endpoint_modulus
                            * old_start_modulus
                            * lift
                        )
                        if new_central != expected:
                            raise AssertionError(
                                (past_word, future_word, new_central, expected)
                            )
                        zero_lifts += lift == 0
    if zero_lifts:
        raise AssertionError(zero_lifts)


def verify_tail_closed_forms(max_h: int) -> None:
    """Audit the twelve parity-split expanding-tail subsequences."""
    thresholds = {
        (0, 0): 4,
        (0, 1): 1,
        (2, 0): 7,
        (2, 1): 5,
        (4, 0): 11,
        (4, 1): 8,
    }
    for (delta, e), first_h in thresholds.items():
        for h in range(first_h, max_h + 1):
            w, residue, steps, odd_steps, base_output = long_branch_closed_data(
                delta, h, e
            )
            formula_residue, formula_steps = long_branch_residue(delta, h, e)
            if (residue, steps) != (formula_residue, formula_steps):
                raise AssertionError((delta, h, e, residue, formula_residue))
            data = first_return_formula(residue)
            if (data.next_s, data.steps, data.odd_steps) != (
                base_output,
                steps,
                odd_steps,
            ):
                raise AssertionError((delta, h, e, data))

            branch = Branch(
                residue,
                steps,
                odd_steps,
                base_output,
                f"delta={delta},h={h},e={e}",
            )
            affine = branch_affine(branch)
            closed_constant = (
                (2**delta + 2) * 3**odd_steps // 9
                - 2 ** (delta + h)
            )
            if affine.constant != closed_constant:
                raise AssertionError((delta, h, e, affine, closed_constant))
            if not (
                affine.multiplier > affine.modulus and affine.constant > 0
            ):
                raise AssertionError((delta, h, e, affine))

            if h + 2 <= max_h:
                _, next_residue, _, _, next_output = long_branch_closed_data(
                    delta, h + 2, e
                )
                residue_increment = (2**delta + 2) // 3
                if next_residue != 4 * residue + residue_increment:
                    raise AssertionError((delta, h, e, residue, next_residue))
                if next_output != 9 * base_output + 2:
                    raise AssertionError((delta, h, e, base_output, next_output))

            # Directly check the repetition congruence for short test depths.
            for repetitions in range(1, 5):
                start = repeated_branch_residue(branch, repetitions)
                if start < repetition_lower_bound(branch, repetitions):
                    raise AssertionError((branch, repetitions, start))
                x = start
                for _ in range(repetitions):
                    step = first_return_formula(x)
                    if step.branch != branch.label:
                        raise AssertionError((branch, repetitions, start, x, step))
                    x = step.next_s


def verify_word_repetition() -> None:
    """Check the repetition congruence on several nontrivial branch words."""
    branch_by_label = {branch.label: branch for branch in branches_through(20)}
    examples = (
        ("delta=0,h=2,e=1",),
        ("s=0 mod 4", "delta=0,h=2,e=1"),
        ("delta=2,h=5,e=1", "s=6 mod 16", "delta=0,h=4,e=0"),
        ("s=6 mod 16", "s=0 mod 4"),
    )
    for labels in examples:
        branches = tuple(branch_by_label[label] for label in labels)
        word = compose_branch_word(branches)
        for z in (0, 1, 2):
            x = word.start_residue + word.modulus * z
            for branch in branches:
                step = first_return_formula(x)
                if step.branch != branch.label:
                    raise AssertionError((labels, z, x, step))
                x = step.next_s
            expected = word.base_output + word.multiplier * z
            if x != expected:
                raise AssertionError((labels, z, x, expected))
            endpoint_residue, endpoint_modulus = word_endpoint_class(word)
            if expected % endpoint_modulus != endpoint_residue:
                raise AssertionError((labels, z, expected, endpoint_residue))
            if reverse_word_input(word, expected) != (
                word.start_residue + word.modulus * z
            ):
                raise AssertionError((labels, z, expected))

        endpoint_residue, endpoint_modulus = word_endpoint_class(word)
        test_start = word.start_residue + 7
        gap = (endpoint_residue - test_start) % endpoint_modulus
        gap_limit = min(endpoint_modulus, gap + 1)
        if unique_gap_from_endpoint_class(
            test_start,
            endpoint_residue,
            endpoint_modulus,
            gap_limit,
        ) != gap:
            raise AssertionError((labels, test_start, gap, gap_limit))

        for repetitions in range(1, 5):
            start = repeated_word_residue(word, repetitions)
            lower_bound = word_repetition_lower_bound(word, repetitions)
            if lower_bound is not None and start < lower_bound:
                raise AssertionError((labels, repetitions, start, lower_bound))
            x = start
            for _ in range(repetitions):
                for branch in branches:
                    step = first_return_formula(x)
                    if step.branch != branch.label:
                        raise AssertionError((labels, repetitions, start, x, step))
                    x = step.next_s


def verify_drift_recurrence() -> None:
    """Compare the exact (H,J) recurrence with literal first returns."""
    for start, return_count in ((5, 20), (117, 30), (1_327, 40), (232_405, 60)):
        x = start
        start_x = 12 * start + 3
        state = DriftState(Fraction(1), Fraction(0))
        for _ in range(return_count):
            data = first_return_formula(x)
            branch = Branch(
                0,
                data.steps,
                data.odd_steps,
                0,
                data.branch,
            )
            previous_compensation = state.compensation
            state = extend_drift(state, branch)
            if state.compensation <= previous_compensation:
                raise AssertionError((start, x, state))
            x = data.next_s
            predicted_x = (start_x + state.compensation) / state.inverse_scale
            if predicted_x.denominator != 1 or predicted_x != 12 * x + 3:
                raise AssertionError((start, x, state, predicted_x))

            ceiling = survival_ceiling(state)
            survives_endpoint = x >= start
            if ceiling is None:
                if not survives_endpoint:
                    raise AssertionError((start, x, state, ceiling))
            elif survives_endpoint != (start_x <= ceiling):
                raise AssertionError((start, x, state, ceiling))


def verify_monotone_word_frontier() -> None:
    """Check increasing cylinder floors against decreasing survival ceilings."""
    orbit_start = 232_405
    orbit_value = orbit_start
    branches: list[Branch] = []
    drift = DriftState(Fraction(1), Fraction(0))
    cumulative_ceiling: Fraction | None = None
    previous_floor = 1
    previous_modulus = 1

    for _ in range(60):
        branch = branch_for_value(orbit_value)
        branches.append(branch)
        orbit_value = first_return_formula(orbit_value).next_s
        drift = extend_drift(drift, branch)
        endpoint_ceiling = survival_ceiling(drift)
        if endpoint_ceiling is not None:
            cumulative_ceiling = (
                endpoint_ceiling
                if cumulative_ceiling is None
                else min(cumulative_ceiling, endpoint_ceiling)
            )

        word = compose_branch_word(tuple(branches))
        positive_floor = (
            word.start_residue if word.start_residue > 0 else word.modulus
        )
        if positive_floor < previous_floor:
            raise AssertionError((branches, previous_floor, positive_floor))
        if positive_floor > previous_floor and positive_floor - previous_floor < previous_modulus:
            raise AssertionError(
                (branches, previous_floor, positive_floor, previous_modulus)
            )

        candidate = positive_floor
        x = candidate
        survives_all = True
        for expected_branch in branches:
            data = first_return_formula(x)
            if data.branch != expected_branch.label:
                raise AssertionError((candidate, expected_branch, data))
            x = data.next_s
            survives_all &= x >= candidate

        frontier_survives = (
            cumulative_ceiling is None
            or 12 * candidate + 3 <= cumulative_ceiling
        )
        if survives_all != frontier_survives:
            raise AssertionError(
                (branches, candidate, cumulative_ceiling, survives_all)
            )

        previous_floor = positive_floor
        previous_modulus = word.modulus


def verify_cylinder_identity(s: int, returns: int) -> None:
    """Verify the exact affine identity for one complete return-word cylinder."""
    base = return_prefixes_raw(s, returns)
    total_q = base[-1].total_steps
    if s >= 2**total_q:
        raise ValueError("test base must be the least residue in its full cylinder")

    for z in (1, 2):
        shifted_s = s + 2**total_q * z
        shifted = return_prefixes_raw(shifted_s, returns)
        for left, right in zip(base, shifted, strict=True):
            expected = (
                left.marker_s
                + 3**left.total_odd_steps
                * 2 ** (total_q - left.total_steps)
                * z
            )
            if right.marker_s != expected:
                raise AssertionError((s, returns, z, left, right, expected))


def descent_records(limit: int) -> list[tuple[int, int]]:
    """Return pairs (s, tau(s)) whenever tau sets a new record."""
    records: list[tuple[int, int]] = []
    best = 0
    for s in range(1, limit + 1):
        tau = first_descent_time(s)
        if tau > best:
            best = tau
            records.append((s, tau))
    return records


def l_intervals(records: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """Convert descent-time records to intervals on which L(m) is constant."""
    result: list[tuple[int, int, int]] = []
    lower_m = 1
    for s, tau in records:
        upper_m = tau - 1
        if lower_m <= upper_m:
            result.append((lower_m, upper_m, s))
        lower_m = tau
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-limit", type=int, default=100_000)
    parser.add_argument("--scan-limit", type=int, default=2_000_000)
    parser.add_argument("--branch-max-h", type=int, default=64)
    parser.add_argument("--cylinder-bound", type=int, default=0)
    parser.add_argument("--cylinder-returns", type=int, default=0)
    parser.add_argument("--crossing-scan-limit", type=int, default=0)
    parser.add_argument("--crossing-max-returns", type=int, default=100_000)
    parser.add_argument("--crossing-word-max-steps", type=int, default=0)
    parser.add_argument("--crossing-word-returns", type=int, default=0)
    parser.add_argument("--crossing-random-trials", type=int, default=0)
    parser.add_argument("--crossing-random-max-bits", type=int, default=256)
    parser.add_argument("--crossing-random-seed", type=int, default=2026120602)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verify_formula(args.verify_limit)
    print(f"formula verified for 0 <= s <= {args.verify_limit:,}")
    verify_integer_offset_recurrence(args.verify_limit)
    print("three-offset integer recurrence verified on the same range")
    verify_branch_residues(args.branch_max_h)
    print(f"branch residues verified for all h <= {args.branch_max_h}")
    shifted_max_steps = max(args.branch_max_h + 6, 14)
    verify_shifted_branch_identity(shifted_max_steps)
    print("unified shifted identity verified on every enumerated return branch")
    verify_optimal_constant_shift(shifted_max_steps)
    print(
        "optimal constant-shift drift bound verified on every enumerated "
        "return branch"
    )
    verify_contraction_fixed_ceilings()
    print("all 34 contraction-branch fixed ceilings verified")
    verify_contraction_endpoint_classes()
    print("all 34 contraction-branch endpoint classes modulo 3**a verified")
    verify_offset_per_step_bound()
    print("uniform eta <= (7/2)g return-branch bound verified")
    verify_amortized_compensation_bound()
    print(
        "amortized first-crossing compensation bound verified: "
        f"J/Q rate <= {float(AMORTIZED_COMPENSATION_RATE):.9f}"
    )
    verify_pair_amortized_compensation_bound()
    print(
        "two-return amortized compensation bound verified: "
        f"counterexample J/Q < {float(COUNTEREXAMPLE_PAIR_RATE_BOUND):.3f}"
    )
    verify_pair_extremal_alphabet_scan()
    print(
        "finite C/E extremal-alphabet scan verified: "
        "the first zero lift occurs at return 13"
    )
    verify_pair_equality_block_scan()
    print(
        "exact equality-block scan verified through 20 blocks: "
        "no complete-block zero lift"
    )
    verify_nonfalling_equality_futures()
    print(
        "nonfalling equality futures verified through 20 blocks: "
        "D_plus(20) has 529 bits and no zero parent lift"
    )
    verify_greedy_equality_first_crossings()
    print(
        "greedy equality first-crossing bound verified through 7,000 blocks: "
        "every maximal ceiling is below 250,000"
    )
    verify_equality_first_crossing_farey_barrier()
    print(
        "D_plus(20) and a certified Farey bracket exclude a first equality "
        "coefficient crossing below "
        f"{EQUALITY_THETA_UPPER_DENOMINATOR:,} blocks"
    )
    verify_first_safe_equality_zero_lift_certificate()
    print(
        "the unique coefficient-safe zero lift found at block 27 is "
        "independently verified and leaves the equality language immediately"
    )
    verify_equality_zero_tail_normal_form()
    print(
        "the four equality zero-tail quotient transitions collapse to two "
        "exact integer valuation rules"
    )
    verify_equality_b_return_run_reduction()
    print(
        "mixed equality zero tails reduce to common-additive B-return maps; "
        "each A-gap is fixed by v2(Y), gaps 0..9 expand, and gaps 10+ contract"
    )
    verify_equality_b_return_dual_valuation()
    print(
        "surviving B returns have exact dual 2-adic/3-adic run coding and "
        "a universal post-return floor of "
        f"{EQUALITY_B_POSTRETURN_MINIMUM:,}"
    )
    verify_equality_b_odd_core_recurrence()
    print(
        "the odd-core recurrence has exact floor 77 and a uniform relative "
        "additive correction below 1.1e-12 per B return"
    )
    verify_equality_b_return_finite_word_cylinders()
    print(
        "finite B-return cylinders and their exact nested-CRT lift recurrence "
        "are verified; zero lift resets the residual quotient to zero"
    )
    verify_equality_b_balanced_quasi_sturmian_certificate()
    print(
        "the least-surplus r=9/10 tail has the certified noncommuting parity "
        "morphism and bounded-run factor-cover data; finite factors through "
        "length 500 have complexity n+20"
    )
    verify_equality_b_high_complexity_balanced_certificate()
    print(
        "an explicit bounded-discrepancy r=9/10 word carries exponential "
        "aligned run complexity, so coefficient balance and complexity alone "
        "do not replace the CRT conditions"
    )
    verify_equality_b_special_factor_gap_identities()
    print(
        "right- and left-special run factors impose the exact predicted "
        "2-adic and 3-adic gaps between their occurrence states"
    )
    verify_equality_b_factor_collision_divisibility()
    print(
        "repeated run factors inside one exact finite orbit obey the full "
        "2-adic cylinder-gap divisibility used by the entropy-height bound"
    )
    verify_equality_b_past_factor_collision_divisibility()
    print(
        "repeated past run factors obey the dual 3-adic endpoint-gap "
        "divisibility used by the backward entropy-height bound"
    )
    verify_equality_b_repayment_excursion_constants()
    print(
        "the r=9/10 surplus excursion identity and its certified repayment "
        "rates are verified"
    )
    verify_equality_b_dense_corridor_counting()
    print(
        "density-typed repayment corridors obey the exact sliding-window "
        "incidence and binary type-count bounds"
    )
    verify_equality_b_two_sided_run_classes()
    print(
        "two-sided 2-adic/3-adic run cylinders are verified; all-nine pairs "
        "minimize through radius 6, while coordinate monotonicity fails at 13"
    )
    verify_equality_b_periodic_zero_chain_obstruction()
    print(
        "eventually periodic coefficient-safe zero chains are excluded: "
        "expanding periods have a finite positive inverse horizon, while "
        "contracting periods exhaust the coefficient budget"
    )
    verify_equality_b_inverse_chain_energy()
    print(
        "nonperiodic reverse chains obey the exact weighted-energy identity; "
        "every positive chain has a finite cumulative suffix-coefficient budget"
    )
    verify_equality_b_zero_predecessor_nesting()
    print(
        "every zero 10-predecessor is nested inside a smaller zero "
        "9-predecessor; the alternative is always terminal because its next "
        "3-adic defect has valuation zero"
    )
    verify_equality_b_endpoint_monotonicity_failure()
    print(
        "endpoint coordinate monotonicity is exactly refuted at length 29; "
        "the saved middle-coordinate word makes the 10-endpoint smaller "
        "than the corresponding 9-endpoint, while an independent grouped "
        "minimum scan still finds the all-nine word globally minimal through 29"
    )
    verify_equality_two_sided_windows()
    print(
        "two-sided equality-window CRT recursion verified: radius-12 minima, "
        "no zero parent lift through radius 12, and D(n) > 2**n "
        "through n=623"
    )
    verify_updated_floor_first_crossings()
    print(
        "updated-floor first crossings eliminated by the power-gap reduction "
        "and the exact Q <= 19 word audit"
    )
    verify_fixed_floor_farey_reduction()
    print(
        "fixed-floor survivor Farey reduction verified: "
        f"Q >= {FIRST_CROSSING_Q_LOWER_BOUND:,}, "
        f"A >= {FIRST_CROSSING_A_LOWER_BOUND:,}"
    )
    verify_counterexample_crossing_farey_reduction()
    print(
        "counterexample first-crossing Farey reduction verified: "
        f"Q >= {COUNTEREXAMPLE_CROSSING_Q_LOWER_BOUND:,}, "
        f"A >= {COUNTEREXAMPLE_CROSSING_A_LOWER_BOUND:,}"
    )
    verify_tail_closed_forms(args.branch_max_h)
    print(
        "expanding-tail closed forms and repetition bounds verified "
        f"for all h <= {args.branch_max_h}"
    )
    verify_word_repetition()
    print(
        "fixed-word repetition, endpoint classes, and reverse maps verified "
        "on four branch words"
    )
    verify_drift_recurrence()
    print("monotone compensation recurrence verified on four record orbits")
    verify_monotone_word_frontier()
    print("monotone cylinder-floor/ceiling frontier verified on a 60-return word")
    if args.crossing_scan_limit:
        (
            no_crossing,
            maximum_crossing_return,
            maximizers,
            survivors,
        ) = verify_first_marker_crossing_bound(
            args.crossing_scan_limit, args.crossing_max_returns
        )
        print(
            "first marker-scale crossing scan:",
            f"1 <= s <= {args.crossing_scan_limit:,},",
            f"no crossing within cutoff={no_crossing:,},",
            f"latest first crossing={maximum_crossing_return},",
            f"maximizers={maximizers[:10]},",
            f"crossing survivors={len(survivors):,}",
        )
    if args.crossing_word_max_steps and args.crossing_word_returns:
        (
            visited_prefixes,
            crossings,
            survivors,
            best_ratio,
            best_start_s,
            best_word_labels,
        ) = scan_first_crossing_branch_words(
            args.crossing_word_max_steps,
            args.crossing_word_returns,
        )
        print(
            "finite first-crossing word scan:",
            f"prefixes={visited_prefixes:,},",
            f"crossings={crossings:,},",
            f"survivors={survivors:,},",
            f"max Theta/B={best_ratio},",
            f"start={best_start_s:,},",
            f"word={best_word_labels}",
        )
    if args.crossing_random_trials:
        (
            no_crossing,
            survivors,
            latest_crossing,
            best_ratio,
            best_data,
        ) = sample_first_marker_crossings(
            args.crossing_random_trials,
            args.crossing_random_max_bits,
            args.crossing_random_seed,
            args.crossing_max_returns,
        )
        print(
            "reproducible random first-crossing sample:",
            f"trials={args.crossing_random_trials:,},",
            f"bits=1..{args.crossing_random_max_bits},",
            f"seed={args.crossing_random_seed},",
            f"no crossing={no_crossing:,},",
            f"survivors={survivors:,},",
            f"latest crossing={latest_crossing},",
            f"max Theta/B={best_ratio},",
            f"best (start, return, endpoint)={best_data}",
        )
    for s, returns in ((5, 13), (117, 18), (1_327, 20), (232_405, 50)):
        verify_cylinder_identity(s, returns)
    print("multi-return cylinder identities verified on four record branches")
    records = descent_records(args.scan_limit)
    print(f"record scan completed for 1 <= s <= {args.scan_limit:,}")
    for lower_m, upper_m, s in l_intervals(records):
        interval = str(lower_m) if lower_m == upper_m else f"{lower_m}-{upper_m}"
        print(f"L({interval}) = {s:,}")

    if args.cylinder_bound and args.cylinder_returns:
        print(
            "cylinder search:",
            f"start <= {args.cylinder_bound:,},",
            f"returns <= {args.cylinder_returns}",
        )
        for return_count, state_count, minimum_start, maximum_bits in cylinder_minima(
            args.cylinder_bound, args.cylinder_returns
        ):
            print(
                f"m={return_count}: states={state_count:,}, "
                f"minimum={minimum_start:,}, max_Q={maximum_bits}"
            )


if __name__ == "__main__":
    main()
