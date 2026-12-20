# Strand segregation and the timing of DNA repair

Numerical replication for Ben Hardisty, *Late DNA repair can leave fewer cells with lesions and more with permanent mutations*, working draft v6.

An initially intact population receives a finite pulse of repair. What happens if we move the last part of that pulse to the start? In the four-locus example with neutral mutations, moving one time unit raises the fraction of cells with a lesion from 24.5% to 31.9% and lowers the fraction with a permanent mutation from 22.4% to 21.7%. Cells with both count in both groups. These are model predictions for the specified schedules.

## Reproduce the results

The tested environment uses CPython 3.12, NumPy 2.3.5 and SciPy 1.17.0. From the repository root on macOS or Linux run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

To also render the figures and table in `output/plots.pdf`, run `python reproduce.py --pdf` with pdfLaTeX and PGFPlots 1.18 available. On Windows use the virtual environment's Python executable in place of the activation step. The numerical run does not require LaTeX.

The runner begins in a temporary directory with the source and a small historical test fixture. It computes all schedules from a constant initial rate, generates 14 data files and the table, then compares them with `reference/`. It writes the checked outputs and logs to `output/`, replacing files of the same names on each successful run. A failed check stops the run. No empirical data or network access are needed after installing dependencies.

## Where to look

| Result | Script under checks/ | Output |
|---|---|---|
| Figure 1 | transfer.py | data_fig1_transfer.dat and transfer.txt |
| Figure 2 | optimize.py | Nine rate profiles in data_fig2_*.dat |
| Figure 3A | optimize.py | data_fig3a_sweep.dat |
| Figure 3B and Table 1 | endpoint_tests.py | data_fig3b_trade.dat and table_rows.tex |
| Figure B1 | linkage.py | data_ld_*.dat and comparison.csv |
| Figure 2A optimality | grid.py | grid.txt |
| Full 35-class equations and independent checks | check_strands.py | audit.txt and strand_counts.csv |

Figure 1 uses percentages. Table 1 and Figure 3B report cells per 10,000. The last two columns of strand_counts.csv count individual lesions and mutated loci per 10,000 cells. The supplied rows refer to the step schedules generated during that run. The v2_markers.txt fixture lets linkage.py check a previous convention for when daughters are eligible to receive fresh lesions. The current model tests eligibility in the parent.

## Numerical method and scope

The optimizer is an independent implementation of the manuscript equations. It propagates the forward and adjoint states across constant-rate intervals by exponentials and integrates within intervals using Gaussian quadrature. The schedules minimize the leading mutation objective numerically. The full nonlinear population system evaluates those schedules separately.

- For error-free repair (theta = 0), a bound-constrained active-set Newton solve refines a 100-interval starting solution on 400 intervals. The code checks feasibility, the threshold inequalities and a convex upper bound on the relative objective gap for the grid problem. This bound excludes time-discretization error.
- For theta = 1, the code uses sequential least squares programming on 100 intervals under the upper budget constraint, refines the interior rates, and checks the multiplier and inequalities. These are stationary candidates. Global optimality is open.
- The instantaneous-copy benchmark uses the analytical arc except at lambda_M = -0.15, where the unconstrained arc exceeds the rate cap. There the benchmark is solved on the 400-interval grid.
- The calculations in checks/endpoint_tests.py include 18 transfer examples and 36 comparisons for the approximation bound. These checks illustrate the analytical results.

The regression check requires identical displayed Table 1 entries. It allows absolute differences up to 0.00101 percentage points for the three-decimal sweep and 0.00000101 in the other data files to accommodate platform rounding. Direct numerical assertions also check derivatives, budgets, probability mass, nonnegative frequencies and the optimality conditions.

## Version history

This code regenerates the v6 numerical inputs without the original optimizer or any compiled Python cache. Compared with the archived v5 plots, individual rates can differ. All entries of Table 1 agree at the printed precision. Four of the 78 percentage differences in Figure 3A change, by at most 0.004 percentage points. The largest change is in the cap-constrained instantaneous-copy benchmark. The v5 manuscript remains a separate record.
