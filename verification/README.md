# Independent verification suite

These 14 scripts are deliberately standalone: none imports
`src/collatz_return_map_analysis.py`.  They duplicate selected derivations with
smaller implementations so a defect in the main module is less likely to be
repeated through a shared call path.

Passing a script has the strength stated in the table below.  A finite scan is
still finite, a stored counterexample is a certificate for that example only,
and a numerical audit is not an analytic proof.

| # | Script | Independently checked result | Strength and limit |
|---:|---|---|---|
| 1 | `01_sparse_weight_minima.py` | Ordinary-Collatz sparse-binary table | Exhaustive maxima for weights 0–5; witness validation only for 6–9 |
| 2 | `02_waiting_time_g.py` | `G(k)=floor(2**(k-2)/3)` | Literal scan through the published `k=20` row; exact construction/lower-bound checks through 64 |
| 3 | `03_first_return_formula.py` | Five-family marker first-return formula and `X` recurrence | Exhaustive for `0 <= s <= 100000` |
| 4 | `04_l_table.py` | Published `L(m)` intervals | Direct scan of every `1 <= s <= 300000`, through `m=50` |
| 5 | `05_density_fractions.py` | Prefix-survivor counts and removal fractions | Exact dynamic programming and rational arithmetic |
| 6 | `06_39_percent_four_interval.py` | 39% word, residue bit lengths, four-interval divisibility | Exact end-to-end examples for bit lengths `s=3..6`; not a theorem for arbitrary words |
| 7 | `07_theta_numeric_audit.py` | `theta`, `C`, `A`, and `c0` transcription | 100-digit numerical audit only; see `THETA_AUDIT.md` |
| 8 | `08_branch_catalog.py` | Long-branch residues and the 34+6 split | Literal returns through `h=32`; exact family count |
| 9 | `09_shifted_affine_identity.py` | Unified shifted identity and constant-shift optimum | Exact rational checks on every branch through 32 steps |
| 10 | `10_cylinder_composition.py` | Multi-return congruence-cylinder identity | Exact lifted checks on four record words through 50 returns |
| 11 | `11_equality_farey_certificate.py` | Large equality-theta Farey bracket | Rigorous rational log bounds; no floating point |
| 12 | `12_zero_tail_periodic.py` | Zero-tail normal form and fixed-period algebra | Exact four-transition audit plus representative expanding/contracting periods |
| 13 | `13_endpoint_counterexamples.py` | Saved length-29 and length-30 failures | Exact fixed counterexample certificates and 15-step greedy descent |
| 14 | `14_endpoint_local_minima.py` | Every tested non-all-9 word has a lowering 10-to-9 move | Exhaustive through the requested length; CI uses 18, the recorded manual audit reached 20 |

## Run the CI-sized suite

```bash
for script in verification/[0-1][0-9]_*.py; do
  python "$script"
done
```

## Reproduce the heavier local-minimum audit

```bash
python verification/14_endpoint_local_minima.py --max-length 20
```

The length-20 run enumerates every binary word at every length from 1 through
20.  Its successful result is a stronger finite boundary than the earlier
length-15 scan, but it does not establish the infinite descent lemma. The
execution receipt is `verification/results/local-minima-through-20.json`.
