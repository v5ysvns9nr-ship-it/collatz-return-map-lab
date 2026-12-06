# Contributing

Corrections, independent reproductions, and counterexamples are welcome.

## Before opening an issue

1. Run `python -m unittest discover -s tests -v`.
2. Check `STATUS.md` to see whether the claim is already marked false or open.
3. Distinguish exact algebra from finite computation and heuristic evidence.

## Mathematical claims

A proposed result should state:

- the exact definitions and quantifiers;
- whether it is a proof, a finite exhaustive computation, or a conjecture;
- the command or derivation needed to reproduce it;
- any external theorem being used, with a primary-source citation.

Finite verification at larger depth is useful evidence, but it does not turn
an infinite statement into a theorem.

## Code changes

- Keep the core verifier free of third-party runtime dependencies when
  practical.
- Prefer exact integer or rational arithmetic.
- Add a lightweight certificate for expensive searches.
- Preserve explicit counterexamples when retiring a conjecture.
- Run the test suite before submitting a pull request.

## Commit identity and privacy

Before committing from a new clone, use the repository owner's GitHub noreply
address rather than a private or relay address:

```bash
git config user.name "Mio"
git config user.email "281649719+v5ysvns9nr-ship-it@users.noreply.github.com"
```

Check the proposed commits with `git log --format='%an <%ae>'`. CI reports a
failure if a reachable commit exposes an Apple private-relay address.
