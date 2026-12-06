#!/usr/bin/env python3
"""End-to-end integer audit of the concrete 39% four-interval word."""

from __future__ import annotations


A = 3**39
Q = 2**61
EXPECTED_BITS = {3: 1_464, 4: 3_904, 5: 9_755, 6: 23_424}


def block(index: int) -> tuple[int, ...]:
    return (1,) * 36 + (0,) * index + (1,) * 3 + (0,) * (22 - index)


BLOCKS = {"#": block(1), "0": block(2), "1": block(3)}


def block_constant(index: int) -> int:
    return A + (19 * 2**index - 27) * 2**36


CONSTANTS = {"#": block_constant(1), "0": block_constant(2), "1": block_constant(3)}


def symbols_through(bit_length: int) -> list[str]:
    result: list[str] = []
    for value in range(1, 2**bit_length):
        result.append("#")
        result.extend(bin(value)[2:])
    return result


def minimum_residue(symbols: list[str]) -> int:
    residue = 0
    current = 0
    odd_scale = 1
    position = 0
    for symbol in symbols:
        for parity in BLOCKS[symbol]:
            if current % 2 != parity:
                residue += 1 << position
                current += odd_scale
            if parity:
                current = (3 * current + 1) // 2
                odd_scale *= 3
            else:
                current //= 2
            position += 1
    return residue


def verify_block_affines() -> None:
    for index in (1, 2, 3):
        multiplier = 1
        denominator = 1
        constant = 0
        odd_count = 0
        for position, parity in enumerate(block(index), start=1):
            if parity:
                constant = 3 * constant + denominator
                multiplier *= 3
                odd_count += 1
            denominator *= 2
            if not 3**odd_count > 2**position:
                raise AssertionError(("nonexpanding prefix", index, position))
        if (multiplier, denominator, constant) != (
            A,
            Q,
            block_constant(index),
        ):
            raise AssertionError((index, multiplier, denominator, constant))


def main() -> None:
    verify_block_affines()
    for bit_length, expected_bits in EXPECTED_BITS.items():
        symbols = symbols_through(bit_length)
        if len(symbols) != bit_length * 2**bit_length:
            raise AssertionError((bit_length, len(symbols)))
        start = minimum_residue(symbols)
        if start.bit_length() != expected_bits:
            raise AssertionError((bit_length, start.bit_length(), expected_bits))

        values = [start]
        for symbol in symbols:
            numerator = A * values[-1] + CONSTANTS[symbol]
            if numerator % Q:
                raise AssertionError(("nonintegral block", bit_length, symbol))
            values.append(numerator // Q)

        k = (bit_length - 1) * 2 ** (bit_length - 1)
        width = (bit_length + 1) * 2 ** (bit_length - 3)
        a, b, c, d = k, k + width, k + 2 * width, k + 3 * width
        for offset in range(width):
            left = CONSTANTS[symbols[a + offset]] + CONSTANTS[symbols[d + offset]]
            right = CONSTANTS[symbols[b + offset]] + CONSTANTS[symbols[c + offset]]
            if left != right:
                raise AssertionError((bit_length, offset, left, right))

        four_difference = values[a] - values[b] - values[c] + values[d]
        if not 0 < four_difference < values[d]:
            raise AssertionError((bit_length, four_difference, values[d]))
        if four_difference % Q**width:
            raise AssertionError(("four-interval divisibility", bit_length))
        if not (start + 3) * A**d > Q ** (width + d):
            raise AssertionError(("four-interval lower bound", bit_length))

    print("PASS 39% word: bit-length table and four-interval certificate s=3..6")


if __name__ == "__main__":
    main()
