# Independent re-run — B. Mathunjwa, 11 Dec 2026

Received as a zip archive in response to the array export for the manuscript
under review. **Read-only.** These scripts are not part of this repo's
pipeline and are not executed by it; their internal paths are `/home/claude/...`
from the machine they ran on, so they will not run here unedited.

They are kept because they are the independent implementation: written from the
defect list alone, against the same exported probability arrays in
`outputs/cached_probabilities/`, without reference to this repo's code. Two
implementations agreeing is the only evidence that the corrected numbers are not
an artefact of either one.

| file | what it is |
|---|---|
| `conformal_fixed.py` | his conformal module — selects the k-th order statistic by rank, `-inf` for an infeasible cell, and his `report()` definitions of set size / excess / per-class coverage |
| `common.py` | loads the export and asserts its `ecg_id` order against `MASTER_RESEARCH_METADATA.csv` |
| `corrected.py` | the runner producing `corrected_results.json` |
| `corrected_results.json` | 12 runs; read by `analysis/15_corrected_pipeline.py::agreement()` |
| `reproduce.py` | his reproduction harness |

## What his run found that this repo's audit had wrong

1. **The off-by-one.** `analysis/lib/conformal.py` had carried
   `np.quantile(s, k/n, method='higher')` over from the original. numpy indexes
   that at `ceil((n-1)·k/n) == k`, the (k+1)-th smallest, so it is wrong whenever
   `k < n` and correct only at `k == n` — which is why the `n=9` and `n=17`
   boundary cells looked right and the error survived review. Fixed; a doctest
   at `n=44, k=41` now pins it.
2. **"Every resample clipped" was false.** See
   `15_corrected_pipeline.py::resample_clip_rates`.
3. **The NB10 small-cell comparison was confounded.** See
   `15_corrected_pipeline.py::small_cell_table`.

## Agreement

`analysis/15_corrected_pipeline.py::agreement` diffs itself against
`corrected_results.json` on every run. Current state: **273 scalars** across
`seed42_submitted`, `seed42_validrule_calweights` and `seed42_corrected`,
max |diff| = **4.44e-16** (floating-point rounding), with zero scalars left
uncompared and unexcused.

It did not start there. The first version compared a hand-picked list of 51
quantities and reported max |diff| = 0.00e+00 — while silently never looking at
`excess` or `full_cov_lab`, both of which disagreed because the two runs define
them differently (see below). A comparator that chooses what to compare will
always report agreement on what it chose. It now walks every scalar in his JSON
and surfaces anything it cannot map.

## Where the two runs use one word for two quantities

Neither changes a result, but merging the two runs' tables without noticing
would have produced a contradiction.

* **`excess`** — his is the net `|S| - |Y|`; ours was the false-positive load
  `|S \ Y|`. They differ by the missed-label count, 0.11–0.15 per record.
  `SetReport` now carries both and `net_excess` is the field that lines up with
  his JSON.
* **`full_cov_lab`** — his denominator is the records that *have* a label; ours
  was all records. 40 of the 2198 TEST records carry no label and are trivially
  covered, so including them inflates the rate by up to 1.0e-2 (Mondrian `80+`).
  `full_cov_labelled` now matches his; `full_cov_all` keeps the other.

## A disagreement that turned out to be mine

The bootstrap intervals were briefly recorded here as not equivalent, on the
grounds that his upper bound (0.11892 on the global all-records slope) sat
outside our Monte-Carlo spread. It sat outside *our* spread at 2000 and 20,000
draws — but his was computed at 1000. Re-run at his n_boot=1000 over 25 seeds,
the upper bound ranges over [0.11658, 0.11932] and the lower over
[0.08199, 0.08445]; both of his values are inside. **The two bootstraps agree.**

A percentile interval from 1000 draws is a noisy estimate of an interval.
Comparing it against one from 20,000 draws will always look like a method
difference, so `slopes()` now reports the interval's own MC spread beside it.

ECE is likewise reconciled: at his `nb=15` this repository's `calibration.ece`
reproduces his `ece()` exactly for all four bands, calibrated and uncalibrated.
The earlier mismatch was ours — 10 bins against his 15.

## One open disagreement

His document quotes the global gradient as `+0.098` and the Mondrian one as
`-0.035`. Those are `ols_slope` in his JSON — a per-record OLS over **every**
TEST record, the 34 top-coded `age=300` sentinels included. The manuscript's
Table V footnote and Section IV both say the top-coded records are dropped,
which gives `+0.2356` and `-0.1984`. Writing `+0.2413 -> +0.098` would read as a
60% collapse in the surviving global gradient; like-for-like it is
`+0.2413 -> +0.2356`, essentially unchanged. Both conventions are now reported
side by side by `slopes()`, each with its n.
