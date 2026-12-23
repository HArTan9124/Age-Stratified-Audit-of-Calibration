# analysis/

Python versions of the notebook pipeline, plus the shared modules the notebooks
and scripts both import.

## Layout

```
analysis/
  1N_*.py            numbered pipeline stages, run top to bottom
  lib/               shared modules, imported by the stages AND the notebooks
  external/          other people's code, read-only, never executed by us
```

The numbering continues the notebooks: `analysis/11_*.py` is the script form of
`notebooks/11_*.ipynb`. `15_corrected_pipeline.py` has no notebook — it was
written after the code review and runs from cached probabilities in seconds.
`16_upstream_validation_weights.py` recomputes what sits upstream of it
(Tables I–III, Section V-B, Fig. 2's inputs) on VALIDATION weights, after
first reproducing the published CAL-weighted values as a receipt; it refuses
to write output if any receipt fails (about 5 minutes on a CPU).
`17_sex_stratified_check.py` splits the headline run (15's variant C, seed 42)
by PTB-XL's binary sex field for the CMPB supplement; it imports 15's functions and
refuses to write unless it reproduces 15's band means and slope (a few seconds).

## lib/ — one implementation per quantity

Nine copies of `conformal_thresholds` and three of `compute_ece` used to live
across the notebooks and scripts. The copies shared their defects, so nine
code paths that looked independent were one error with nine faces; that is what
let a single arithmetic mistake reach the manuscript through four apparently
separate confirmations. Each module here is the only implementation, and it is
doctested.

| module | what it owns |
|---|---|
| `conformal.py` | split-conformal quantiles and thresholds, with degenerate cells reported rather than clipped away; prediction-set scoring |
| `calibration.py` | expected calibration error, 15 bins, every record binned |
| `decisions.py` | probabilities to label decisions, with the rule named — `rule` has no default anywhere, because "exact-match" meant three different things across the released code |

Each stage keeps the **released** rule beside the corrected one, under an
explicit name (`conformal_thresholds_as_released`, `thresholds_as_submitted`),
byte-identical to what produced the submitted numbers. That is deliberate: the
submitted figures stay reproducible, and they cannot be mistaken for new ones.

Imports go through `sys.path`, since the numbered filenames are not importable
module names:

```python
sys.path.insert(0, str(Path(__file__).resolve().parent / 'lib'))
import conformal as C
```

Run the doctests with:

```bash
for m in conformal calibration decisions; do .venv/bin/python -I -m doctest analysis/lib/$m.py; done
```

## external/

`external/bheki_rerun/` holds B. Mathunjwa's independently written re-run of the
corrected pipeline. Its paths are from the machine it ran on and it is never
executed here. `15_corrected_pipeline.py` diffs itself against its
`corrected_results.json` on every run — currently 273 scalars at max |diff|
4.4e-16, with every scalar either compared or excused by name.
