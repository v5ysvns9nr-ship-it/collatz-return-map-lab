#!/usr/bin/env python3
"""Independent exact certificates for the saved endpoint counterexamples."""

from __future__ import annotations


INCREMENT = 252_469


def endpoint(word: tuple[int, ...]) -> int:
    modulus = 1
    multiplier = 1
    constant = 0
    for run in word:
        branch_modulus = 2 ** (28 + 27 * run)
        branch_multiplier = 3 ** (18 + 17 * run)
        branch_constant = INCREMENT * 2 ** (27 * run)
        constant = branch_multiplier * constant + branch_constant * modulus
        multiplier *= branch_multiplier
        modulus *= branch_modulus
    return constant * pow(modulus, -1, multiplier) % multiplier


def decode(bits: str) -> tuple[int, ...]:
    return tuple(9 + int(bit) for bit in bits)


def main() -> None:
    word_nine = decode("01000100100100000111111100010")
    word_ten = decode("01000100100100100111111100010")
    differences = [
        index for index, pair in enumerate(zip(word_nine, word_ten, strict=True))
        if pair[0] != pair[1]
    ]
    if len(differences) != 1:
        raise AssertionError(differences)
    if not endpoint(word_ten) < endpoint(word_nine):
        raise AssertionError("saved coordinate counterexample no longer decreases")

    adjacent = decode("110001000010101111110100110010")
    adjacent_endpoint = endpoint(adjacent)
    for position in (14, 15):
        if adjacent[position] != 10:
            raise AssertionError((position, adjacent[position]))
        changed = adjacent[:position] + (9,) + adjacent[position + 1 :]
        if not endpoint(changed) > adjacent_endpoint:
            raise AssertionError(("central descent unexpectedly exists", position))

    current = adjacent
    moves = 0
    while 10 in current:
        current_endpoint = endpoint(current)
        for position, run in enumerate(current):
            if run == 10:
                changed = current[:position] + (9,) + current[position + 1 :]
                if endpoint(changed) < current_endpoint:
                    current = changed
                    moves += 1
                    break
        else:
            raise AssertionError(("greedy descent stuck", current))
    if moves != 15 or set(current) != {9}:
        raise AssertionError((moves, current))

    print("PASS length-29 and length-30 endpoint counterexample certificates")


if __name__ == "__main__":
    main()
