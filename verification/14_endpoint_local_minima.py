#!/usr/bin/env python3
"""Exact exhaustive search for non-all-9 endpoint local minima.

The implementation is independent of ``src/collatz_return_map_analysis.py``.
It reuses prefix constants and precomputes the modular inverse once per
length/10-count group, which is substantially faster than rebuilding every
word affine map from scratch.
"""

from __future__ import annotations

import argparse


INCREMENT = 252_469
A9 = 3**171
A10 = 3**188
C9 = INCREMENT * 2**243
C10 = INCREMENT * 2**270


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-length",
        type=int,
        default=18,
        help="check every length from 1 through this value (default: 18)",
    )
    return parser.parse_args()


def search(max_length: int) -> None:
    if max_length < 1:
        raise ValueError("max_length must be positive")

    constants = [0]
    ten_counts = bytearray([0])
    for length in range(1, max_length + 1):
        previous_length = length - 1
        input_moduli = [
            1 << (271 * previous_length + 27 * count)
            for count in range(previous_length + 1)
        ]
        next_constants = [0] * (2 * len(constants))
        next_counts = bytearray(2 * len(constants))
        for index, constant in enumerate(constants):
            count = ten_counts[index]
            old_modulus = input_moduli[count]
            next_constants[2 * index] = A9 * constant + C9 * old_modulus
            next_constants[2 * index + 1] = A10 * constant + C10 * old_modulus
            next_counts[2 * index] = count
            next_counts[2 * index + 1] = count + 1
        constants = next_constants
        ten_counts = next_counts

        endpoint_moduli = [
            3 ** (171 * length + 17 * count) for count in range(length + 1)
        ]
        inverse_inputs = [
            pow(
                1 << (271 * length + 27 * count),
                -1,
                endpoint_moduli[count],
            )
            for count in range(length + 1)
        ]
        endpoints = [
            constant * inverse_inputs[count] % endpoint_moduli[count]
            for constant, count in zip(constants, ten_counts, strict=True)
        ]

        if min(endpoints) != endpoints[0]:
            minimizing_mask = min(range(len(endpoints)), key=endpoints.__getitem__)
            raise AssertionError(
                ("all-9 is not global minimum", length, minimizing_mask)
            )
        for mask in range(1, 1 << length):
            current = endpoints[mask]
            remaining = mask
            while remaining:
                bit = remaining & -remaining
                if endpoints[mask ^ bit] < current:
                    break
                remaining -= bit
            else:
                word = format(mask, f"0{length}b")
                raise AssertionError(("non-all-9 local minimum", length, word))

        print(f"length {length}: no non-all-9 local minimum")


def main() -> None:
    args = parse_args()
    search(args.max_length)
    print(f"PASS exhaustive endpoint descent property through length {args.max_length}")


if __name__ == "__main__":
    main()
