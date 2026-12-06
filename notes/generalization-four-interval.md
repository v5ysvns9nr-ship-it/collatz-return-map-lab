# Four-interval cancellation: scope and one complete example

This note isolates the reusable algebra behind the concrete 39% operation
word.  It is a sufficient-condition lemma plus an executable example, not a
claim that every admissible Collatz word contains the required four intervals.

## Common-affine setup

Let a finite alphabet of blocks act by

\[
QX_{j+1}=AX_j+b(\tau_j),
\]

where `A` and `Q` are common positive coprime integers, `A/Q>1`, and every
additive term is positive.  Choose four block starts `a<b<c<d`.  If, for
`0 <= t < D`,

\[
b(\tau_{a+t})+b(\tau_{d+t})
=b(\tau_{b+t})+b(\tau_{c+t}),
\]

then

\[
Y_t=X_{a+t}-X_{b+t}-X_{c+t}+X_{d+t}
\]

satisfies `Q Y_(t+1)=A Y_t`.  Integrality and `gcd(A,Q)=1` give
`Q**D | Y_0`.  If growth between `c` and `d` also makes
`0<Y_0<X_d`, this divisibility yields a lower bound on the initial value.

The cancellation identity is exact.  The existence of suitable intervals and
the positivity of `Y_0` are separate obligations in every new application.

## Concrete 39% block family

Use

\[
W_i=U^{36}E^iU^3E^{22-i}\quad(i=1,2,3),
\]

where `U(x)=(3x+1)/2` and `E(x)=x/2`.  Every block has 39 odd operations,
61 halvings, and 100 ordinary Collatz steps.  Its affine data are

\[
A=3^{39},\quad Q=2^{61},\quad
b_i=A+(19\cdot2^i-27)2^{36}.
\]

Assign `#`, `0`, and `1` to `W_1`, `W_2`, and `W_3`.  Read the symbol word

```text
#1#10#11#100#101#110#111...
```

formed by a separator followed by the binary representation of each positive
integer.  In the section containing all `s`-bit integers, the four quarters
with prefixes `100`, `101`, `110`, and `111` satisfy the additive cancellation
coordinate by coordinate.

The standalone verifier constructs the unique least input residue for the
entire parity word, applies every affine block, and checks both
`Q**D | Y_0` and the exact lower-bound inequality.

| Largest binary length `s` | Ordinary steps | Least input bit length |
|---:|---:|---:|
| 3 | 2,400 | 1,464 |
| 4 | 6,400 | 3,904 |
| 5 | 16,000 | 9,755 |
| 6 | 38,400 | 23,424 |

Reproduce the table and cancellation certificate with:

```bash
python verification/06_39_percent_four_interval.py
```

## What this does not generalize

- It does not prove that an arbitrary 39% word contains four cancellable
  intervals.
- It does not cover arbitrary varying multipliers; the common `A,Q` pair is
  essential to this argument.
- It does not prove `L(m) -> infinity` and therefore is not a Collatz proof.
- Reordering symbols in a way that preserves the four aligned multisets keeps
  the certificate; an unrestricted reordering need not.
