#!/usr/bin/env python3
"""Independent multi-return cylinder identity audit."""

from __future__ import annotations


def v2(n: int) -> int:
    return (n & -n).bit_length() - 1


def first_return(s: int) -> tuple[int, int, int]:
    if s % 4 == 0:
        return 3 * (s // 4), 2, 1
    if s % 16 == 6:
        return 3 * ((s - 6) // 16) + 1, 4, 1
    delta = 0 if s % 2 else 2 if s % 8 == 2 else 4
    z = (9 * s + 2) // 2**delta
    h = v2(z + 1)
    d = 3**h * ((z + 1) // 2**h)
    e = ((d - 1) // 2) % 2
    return (3**e * d - 9) // 36, delta + h + 2, h + e


def prefixes(s: int, returns: int) -> list[tuple[int, int, int]]:
    result: list[tuple[int, int, int]] = []
    current = s
    total_steps = 0
    total_odds = 0
    for _ in range(returns):
        current, steps, odds = first_return(current)
        total_steps += steps
        total_odds += odds
        result.append((current, total_steps, total_odds))
    return result


def main() -> None:
    cases = ((5, 13), (117, 18), (1_327, 20), (232_405, 50))
    for start, returns in cases:
        base = prefixes(start, returns)
        total_steps = base[-1][1]
        for lift in (1, 2):
            shifted_start = start + 2**total_steps * lift
            shifted = prefixes(shifted_start, returns)
            for left, right in zip(base, shifted, strict=True):
                endpoint, prefix_steps, prefix_odds = left
                expected = (
                    endpoint
                    + 3**prefix_odds * 2 ** (total_steps - prefix_steps) * lift
                )
                if right[0] != expected:
                    raise AssertionError(
                        (start, returns, lift, left, right, expected)
                    )

    print("PASS multi-return cylinder identities on four record branches")


if __name__ == "__main__":
    main()
