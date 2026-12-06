# Reproducibility

## Environment

- Python 3.11 or later
- No third-party runtime dependencies
- Integer arithmetic is exact; floating-point values are used only for
  human-readable diagnostics where explicitly indicated

## Fast certificate suite

From the repository root:

```bash
python -m unittest discover -s tests -v
```

This checks the saved endpoint counterexamples, small first-return identities,
and selected exact recurrence certificates.

## Structural audit

```bash
python src/collatz_return_map_analysis.py \
  --verify-limit 5000 \
  --scan-limit 10000 \
  --branch-max-h 32
```

On the development environment this took about one minute. Runtime is
hardware-dependent.

## Expensive meet-in-the-middle certificates

The following searches reproduce the saved length-29 coordinate failure and
the length-30 adjacent-10 failure. They are intentionally excluded from the
fast CI job.

```bash
PYTHONPATH=src python - <<'PY'
from collatz_return_map_analysis import (
    equality_b_adjacent_ten_middle_counterexample,
    equality_b_endpoint_middle_monotonicity_counterexample,
)

coordinate = equality_b_endpoint_middle_monotonicity_counterexample(14)
adjacent = equality_b_adjacent_ten_middle_counterexample(14)

assert coordinate is not None
assert adjacent is not None

print("coordinate word with 9:", "".join(str(x - 9) for x in coordinate[0]))
print("coordinate word with 10:", "".join(str(x - 9) for x in coordinate[1]))
print("adjacent word:", "".join(str(x - 9) for x in adjacent[0]))
PY
```

Expected words:

```text
coordinate word with 9:  01000100100100000111111100010
coordinate word with 10: 01000100100100100111111100010
adjacent word:            110001000010101111110100110010
```

## Full endpoint minimization

`equality_b_binary_endpoint_minimum(length)` exactly minimizes over all binary
9/10 words using grouped circular nearest-neighbor queries. Runtime grows
quickly with `length`; results beyond the values listed in `STATUS.md` should
be reported with the exact command, Python version, runtime, and returned word.

## Reporting a mismatch

Please include:

1. Python version and operating system.
2. Exact command and complete traceback or differing output.
3. The binary run word, using `0` for 9 and `1` for 10.
4. Whether the mismatch is in a direct certificate or an expensive search.
