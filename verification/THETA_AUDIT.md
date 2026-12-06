# Numerical audit of the theta-section constants

The working notes define

\[
\theta=\frac23\log_2(1+\sqrt3),\qquad
C=2^{1+\theta}(3^{2/3}+1),
\]

\[
A=\frac{C2^\theta}{1-2^{\theta-1}},\qquad
c_0=C^{-1/\theta}e^{-A/3}.
\]

`07_theta_numeric_audit.py` evaluates these expressions with 100 decimal
digits and checks the stored transcription.  The audited values are

| Constant | Numerical value |
|---|---:|
| `theta` | `0.966656208984330565947441706708252771...` |
| `1/theta` | `1.034493950078388142571299445574824427...` |
| `C` | `12.038851178739273471341940155688185664...` |
| `A` | `1029.784138920024268707834950441790651712...` |
| `c0` | `6.391727912824202922474730407779652579...e-151` |

## Audit boundary

This record confirms that the formulas and decimal constants agree.  It does
not independently prove the orbit-counting inequality used to derive `C`, the
reciprocal-sum bound used to derive `A`, or the resulting lower-bound theorem.
Those are analytic claims in the research notes and must be reviewed as
mathematics, not inferred from this numerical output.  In particular, the tiny
positive value of `c0` is not evidence that the remaining Collatz bottleneck is
resolved.
