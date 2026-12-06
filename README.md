# Collatz Return Map Lab

Experimental and computational research on Collatz first-return maps,
affine congruence classes, and exact counterexample searches.

> [!IMPORTANT]
> This repository does **not** contain a proof of the Collatz conjecture.
> It contains exact algebraic identities, reproducible finite computations,
> working conjectures, and explicit counterexamples to discarded approaches.

## Overview

The accelerated Collatz map used here is

\[
T(x)=
\begin{cases}
x/2 & (x\text{ even}),\\
(3x+1)/2 & (x\text{ odd}).
\end{cases}
\]

Much of the project studies the first-return map on markers of the form
\(9s+2\). Finite return words are represented by exact affine maps and by
their compatible 2-adic input and 3-adic endpoint classes. This makes it
possible to audit identities with integer arithmetic and to replace some
exponential searches with meet-in-the-middle searches.

## Current results

- Exact first-return, affine-composition, cylinder, and endpoint-class
  identities are implemented and checked independently in code.
- The all-9 endpoint word is the exact minimum for every length
  \(m\le24\), and separately for \(m=29,30,31\), within the binary
  9/10 return-word model.
- Coordinatewise endpoint monotonicity is false. An exact length-29
  counterexample is recorded and verified.
- The proposed adjacent-10 descent lemma is also false. A length-30 exact
  counterexample is

  ```text
  110001000010101111110100110010
  ```

  where `0` denotes run 9 and `1` denotes run 10.
- The weaker claim that every non-all-9 word has *some* endpoint-lowering
  10-to-9 move survives exhaustive testing through length 20. It remains
  unproved and may still be false at greater length.
- Fourteen standalone verification programs now reproduce the main finite
  tables, exact identities, numerical constants, and saved counterexamples
  without importing the principal analysis module.

See [STATUS.md](STATUS.md) for the claim-by-claim boundary between exact
identities, finite computation, refuted conjectures, and open problems.

## Repository layout

```text
src/collatz_return_map_analysis.py  Exact arithmetic and search code
tests/test_certificates.py          Fast regression certificates
verification/                       Standalone independent audits
notes/research-notes-ja.md          Detailed Japanese working notes
notes/research-roadmap-ja.md        Historical roadmap and route changes
notes/generalization-four-interval.md  Scoped four-interval example
notes/positive-lift-target.md       Exact next theorem target
STATUS.md                           Authoritative research status
REPRODUCIBILITY.md                  Commands and expected certificates
```

The historical working notes deliberately preserve failed approaches and
intermediate reasoning. They are not the authoritative statement of what is
currently believed.

## Quick start

Python 3.11 or later is recommended. The project currently uses only the
Python standard library.

```bash
python -m unittest discover -s tests -v
python src/collatz_return_map_analysis.py \
  --verify-limit 5000 \
  --scan-limit 10000 \
  --branch-max-h 32
for script in verification/[0-1][0-9]_*.py; do python "$script"; done
```

The second command runs the structural audit and a small record scan. Larger
meet-in-the-middle searches are documented in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Research policy

- A finite computation is never presented as an infinite proof.
- A conjecture is downgraded immediately when an exact counterexample is
  found.
- Expensive results must have a lightweight direct certificate in the test
  suite or analysis module.
- New mathematical claims should identify whether they are an exact identity,
  an exhaustive finite result, a heuristic observation, or a conjecture.

## AI assistance

This project was developed with AI-assisted mathematical exploration and code
generation. AI output is not treated as proof. Published claims are intended
to be backed by explicit derivations or reproducible exact-integer checks.

## 日本語での位置づけ

これはコラッツ予想の証明ではありません。第一帰還写像を合同類とアフィン写像で
表し、成立する補題と失敗する予想を厳密計算で切り分けるための研究ノートです。
現在有効な結果は [STATUS.md](STATUS.md)、詳しい探索履歴は `notes/` を参照して
ください。

## License

Source code is licensed under the [MIT License](LICENSE). Documentation and
research notes are licensed under
[CC BY 4.0](LICENSE-DOCS.md).
