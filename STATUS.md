# Research Status

Last updated: 2026-12-07

This file is the authoritative high-level status of the repository. The
working notes contain historical claims that were later weakened or refuted.

## Bottom line

The Collatz conjecture is **not proved** here. The present work provides an
exact computational framework for a first-return map, several verified finite
results, and explicit counterexamples to tempting monotonicity arguments.

## Claim ledger

| Claim | Status | Evidence |
|---|---|---|
| First-return branches admit exact affine and congruence representations | Exact identity, executable audit | `src/collatz_return_map_analysis.py` |
| Finite return words determine unique 2-adic input and 3-adic endpoint classes | Exact identity, executable audit | Cylinder and endpoint verification functions |
| Fixed eventually periodic zero-lift tails can be excluded in the analyzed return model | Derived result with exact arithmetic checks | Periodic inverse-chain verifier |
| The all-9 endpoint is globally minimal among 9/10 words | Exhaustively verified only for \(m\le24\) and \(m=29,30,31\) | Grouped meet-in-the-middle minimizer |
| Every 9-to-10 coordinate change raises the endpoint | **False** | Exact length-29 counterexample |
| Every adjacent pair of 10s has a lowering 10-to-9 move | **False** | Exact length-30 counterexample |
| Every non-all-9 word has at least one lowering 10-to-9 move | Open; exhaustively verified only through length 15 | Direct finite scan |
| \(L(m)\to\infty\) for the marker first-return map | Open | Main research target |
| The Collatz conjecture follows from the current notes | **Not established** | Missing infinite argument |

## Saved exact counterexamples

Write run 9 as `0` and run 10 as `1`.

### Coordinatewise monotonicity failure

```text
with 9:  01000100100100000111111100010
with 10: 01000100100100100111111100010
```

Only the central coordinate changes. The endpoint for the word with 10 is
strictly smaller. Direct CRT evaluation is included in the regression
certificate.

### Adjacent-10 descent failure

```text
110001000010101111110100110010
```

The central coordinates 14 and 15 (zero-based) are both 10. Replacing either
one alone by 9 makes the endpoint larger. This word is not a full local
minimum: other 10 coordinates lower the endpoint, and a greedy descent reaches
the all-9 word in 15 moves.

## Open bottleneck

The remaining binary endpoint route asks whether a genuine non-all-9 local
minimum exists: a word for which *every* 10-to-9 move fails to lower the
endpoint. A finite failure to find one would not prove nonexistence. A useful
next computation would therefore be an exact meet-in-the-middle or
branch-and-bound search designed specifically for these simultaneous local
conditions.

Until that is resolved, the repository should be cited as computational
research and counterexample analysis, not as a proof announcement.
