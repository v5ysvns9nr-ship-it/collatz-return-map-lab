#!/usr/bin/env python3
"""Independent direct scan of the published L(m) intervals through m=50."""

from __future__ import annotations


EXPECTED = (
    (1, 1, 1),
    (2, 13, 5),
    (14, 18, 117),
    (19, 20, 1_327),
    (21, 23, 1_681),
    (24, 28, 7_509),
    (29, 31, 7_521),
    (32, 37, 45_045),
    (38, 40, 114_645),
    (41, 44, 187_669),
    (45, 50, 232_405),
)


def v2(n: int) -> int:
    return (n & -n).bit_length() - 1


def first_return(s: int) -> int:
    if s % 4 == 0:
        return 3 * (s // 4)
    if s % 16 == 6:
        return 3 * ((s - 6) // 16) + 1
    delta = 0 if s % 2 else 2 if s % 8 == 2 else 4
    z = (9 * s + 2) // 2**delta
    h = v2(z + 1)
    d = 3**h * ((z + 1) // 2**h)
    e = ((d - 1) // 2) % 2
    return (3**e * d - 9) // 36


def descent_time(s: int) -> int:
    current = s
    for count in range(1, 10_001):
        current = first_return(current)
        if current < s:
            return count
    raise AssertionError(("no descent", s))


def main() -> None:
    records: list[tuple[int, int]] = []
    record_time = 0
    for s in range(1, 300_001):
        current_time = descent_time(s)
        if current_time > record_time:
            record_time = current_time
            records.append((s, current_time))

    intervals: list[tuple[int, int, int]] = []
    lower = 1
    for s, tau in records:
        if lower <= tau - 1:
            intervals.append((lower, tau - 1, s))
        lower = tau
    observed = tuple(interval for interval in intervals if interval[0] <= 50)
    if observed != EXPECTED:
        raise AssertionError((observed, EXPECTED))

    print("PASS direct L(m) scan: all published intervals through m=50")


if __name__ == "__main__":
    main()
