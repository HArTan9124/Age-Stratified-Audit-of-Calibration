"""Code-level checks behind the third-round review answers.

Inputs : the .npz written by review_dump_nb11_probabilities.py, plus the committed
         NB11 / NB14 JSON outputs.
Output : review_checks.json next to the manuscript, and a printed summary.

Checks
  1. Coverage definition: which event reproduces Table V (full-set vs per-class).
  2. Calibration-split reuse: are the conformal sets invariant to temperature scaling?
  3. Slope estimators: per-record OLS (Table VI) vs band-midpoint fit (Table VIII,
     Fig. 6c) and the number of top-coded (age = 300) records excluded from the OLS.
  4. Released vs corrected conformal rule, and which calibration cells cannot
     support alpha at all. Added 11 Dec 2026, after the code review: checks 1-3
     all called a local copy of the defective quantile, so they validated the
     manuscript against itself.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
# The single shared conformal implementation. A check must not carry its own copy
# of the thing it is checking.
sys.path.insert(0, str(ROOT / 'analysis' / 'lib'))
import conformal as C  # noqa: E402
VAL = ROOT / 'outputs' / 'dataset_validation'
OUT = Path(__file__).resolve().parents[1] / 'review_checks.json'
BANDS = ['<40', '40-65', '65-80', '80+']
MIDS = np.array([32.5, 52.5, 72.5, 85.0])
ALPHA = 0.10

z = np.load(sys.argv[1])
y_cal, y_test, age_cal, age_test = z['y_cal'], z['y_test'], z['age_cal'], z['age_test']


def band_masks(a):
    return [a < 40, (a >= 40) & (a < 65), (a >= 65) & (a < 80), a >= 80]


def conformal_thresholds_as_released(p, y):
    """VERBATIM the released rule, both defects included.

    This function is the reason this script could not have caught the problem it
    was written to check. Its docstring used to read "Identical to NB11", and
    that was accurate: the check imported the very arithmetic it was validating,
    so a check and its subject agreed by construction. Any quantity derived from
    it here is a reproduction of the submitted numbers and nothing more.

      1. `min(1.0, ...)` clips the quantile level when the required order
         statistic does not exist, substituting max(scores) for +inf.
      2. `np.quantile(s, k/n, method='higher')` returns the (k+1)-th smallest,
         not the k-th, whenever k < n.
    """
    thr = np.zeros(y.shape[1])
    for k in range(y.shape[1]):
        s = 1.0 - p[y[:, k] == 1, k]
        n = len(s)
        thr[k] = 1.0 - np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method='higher')
    return thr


def conformal_sets(p_cal, p_test, scheme, rule='released'):
    """Prediction sets under either rule. `rule='corrected'` uses the shared module."""
    bc, bt = band_masks(age_cal), band_masks(age_test)
    thr_fn = (conformal_thresholds_as_released if rule == 'released'
              else lambda p, y: C.per_class_thresholds(p, y, ALPHA).thresholds)
    g = thr_fn(p_cal, y_cal)
    S = np.zeros_like(y_test, dtype=int)
    for i in range(4):
        thr = g if scheme == 'GLOBAL' else thr_fn(p_cal[bc[i]], y_cal[bc[i]])
        S[bt[i]] = (p_test[bt[i]] >= thr).astype(int)
    return S


res = {'coverage': {}, 'temperature_invariance': {}, 'slopes': {},
       'released_vs_corrected_rule': {}, 'infeasible_cells': []}
bt = band_masks(age_test)
for scheme in ('GLOBAL', 'MONDRIAN'):
    S = conformal_sets(z['p_cal_c'], z['p_test_c'], scheme, 'released')
    S_raw = conformal_sets(z['p_ens_cal'], z['p_ens_test'], scheme, 'released')
    res['temperature_invariance'][scheme] = dict(differing_decisions=int((S != S_raw).sum()),
                                                 total_decisions=int(S.size))
    res['coverage'][scheme] = {}
    for b, m in zip(BANDS, bt):
        Sb, Yb = S[m], y_test[m]
        res['coverage'][scheme][b] = dict(
            mean_set_size=float(Sb.sum(1).mean()),
            full_set=float((Sb >= Yb).all(1).mean()),
            full_set_labelled_only=float((Sb >= Yb).all(1)[Yb.sum(1) > 0].mean()),
            label_level_pooled=float((Sb * Yb).sum() / Yb.sum()),
            per_class_macro=float(np.mean([(Sb[:, k] * Yb[:, k]).sum() / Yb[:, k].sum()
                                           for k in range(Yb.shape[1])])))
# ------------------------------------------------- the check this script lacked
# Diff the released rule against the corrected one, instead of assuming them
# equal. Had this been here, the review would have caught this before release.
bc = band_masks(age_cal)
res['infeasible_cells'] = C.infeasible_cells(
    y_cal, dict(zip(BANDS, bc)), alpha=ALPHA)
res['min_n_for_finite_quantile'] = C.min_n_for_finite_quantile(ALPHA)
for scheme in ('GLOBAL', 'MONDRIAN'):
    S_rel = conformal_sets(z['p_cal_c'], z['p_test_c'], scheme, 'released')
    S_cor = conformal_sets(z['p_cal_c'], z['p_test_c'], scheme, 'corrected')
    sizes = {}
    for rule, S in (('released', S_rel), ('corrected', S_cor)):
        by_band = [float(S[m].sum(1).mean()) for m in bt]
        sizes[rule] = dict(
            band_means=dict(zip(BANDS, by_band)),
            band_midpoint_slope_per_decade=float(np.polyfit(MIDS, by_band, 1)[0] * 10),
            pct_80plus_vs_under40=round(100 * (by_band[3] / by_band[0] - 1), 1))
    res['released_vs_corrected_rule'][scheme] = dict(
        **sizes, differing_decisions=int((S_rel != S_cor).sum()),
        total_decisions=int(S_rel.size))

res['n_test_records_without_superclass'] = int((y_test.sum(1) == 0).sum())

nb11 = json.load(open(VAL / '11_confound_and_trend_tests.json'))
nb14 = json.load(open(VAL / '14_full_ensemble_multiseed.json'))
nb11_head = json.loads(subprocess.run(
    ['git', '-C', str(ROOT), 'show', 'ab1cf463:outputs/dataset_validation/11_confound_and_trend_tests.json'],
    check=True, capture_output=True, text=True).stdout)
for key, tag in (('conformal_set_size_mondrian', 'set_size_mondrian'),
                 ('conformal_set_size_global', 'set_size_global')):
    t = nb11['trend_tests'][key]
    res['slopes'][tag] = dict(
        per_record_ols_table6=t['ols_unadjusted']['beta'],
        ols_n_used=t['n'] - t['n_topcoded_excluded'],
        ols_n_topcoded_excluded=t['n_topcoded_excluded'],
        band_midpoint_table8_seed42=nb14['seeds']['42'][tag]['slope_per_decade'],
        band_midpoint_recomputed=float(np.polyfit(MIDS, list(nb14['seeds']['42'][tag]['band_means'].values()), 1)[0] * 10))
stab = nb11_head['calibration_resampling_stability']
res['slopes']['set_size_mondrian']['band_midpoint_300_resample_mean_record_level'] = stab['slope_per_decade']['mean']
res['slopes']['set_size_mondrian']['resample_band_means_record_level'] = {b: v['mean'] for b, v in stab['set_size'].items()}
res['snr_coefficient_mondrian_ols_after_m1_fix'] = nb11['trend_tests']['conformal_set_size_mondrian']['covariate_terms']['snr_db']
res['n_topcoded'] = dict(test=int((age_test == 300).sum()), cal=int((age_cal == 300).sum()))

OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
