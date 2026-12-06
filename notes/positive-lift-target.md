# Next theorem target: infinitely many positive endpoint lifts

The exact finite local-minimum search now finds no non-all-9 obstruction
through word length 20.  That is evidence for continuing the endpoint route,
not an infinite conclusion.

For a finite suffix word `w`, let `E(w)` be the least nonnegative representative
of its 3-adic endpoint class and let `A(w)` be the endpoint modulus.  Prepending
a run `r` gives an exact lift

\[
E(rw)=E(w)+A(w)\,\ell(r,w),\qquad \ell(r,w)\ge0.
\]

A zero lift means the same least endpoint has one more integral predecessor.
A positive lift raises the least representative by at least the entire old
endpoint modulus.  Therefore infinitely many positive lifts along an infinite
reverse chain force its least compatible endpoints to be unbounded.

## Candidate lemma

Every coefficient-safe, admissible, non-eventually-periodic reverse B-return
chain has `ell(r_n,w_n)>0` for infinitely many prepend positions.

Eventually periodic chains are handled separately by the fixed-period
obstruction.  The statement above is still unproved for genuinely
nonperiodic chains.  It must not be replaced by a density statement or by the
finite observation that no zero lift occurred below a chosen depth.

## Completion conditions

1. State admissibility and coefficient safety with explicit quantifiers.
2. Prove the lift conclusion uniformly for every nonperiodic chain, or give an
   exact counterexample and retire the route.
3. Show explicitly that unbounded endpoint representatives exclude a fixed
   positive integer from every sufficiently deep cylinder.
4. Connect that exclusion to the marker statement `L(m) -> infinity` without
   assuming the desired conclusion.
5. Keep finite searches as regression certificates only.

The length-20 descent scan is related evidence, but its one-coordinate local
inequality is not itself equivalent to this positive-lift lemma.
