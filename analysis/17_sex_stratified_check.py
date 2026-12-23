"""Sex-stratified check of the age gradient in conformal set size (CMPB, Supplement S5).

Why this script exists
----------------------
The CMPB Guide for Authors asks every paper to address sex and gender, or to
declare their absence as a limitation. Dr. Mathunjwa's review of 22 Dec 2026
offered two routes: one sentence in Limitations, or a short sex-stratified
check in the supplement. PTB-XL records binary sex for every record, so the
check costs nothing but a split of numbers we already compute.

What it does
------------
1. Rebuilds the headline run, variant C of `analysis/15_corrected_pipeline.py`
   (seed 42, weights on VALIDATION, valid conformal quantile, one global
   threshold), by importing that script's own functions. Nothing is
   re-implemented, so the per-record prediction sets are the published ones.
2. Receipt: the rebuilt band means and slope must equal what 15 wrote to its
   JSON. If they do not, the script exits non-zero and writes nothing.
3. Splits the TEST records by PTB-XL's `sex` field (0 = male, 1 = female) and
   reports, per sex: set size by age band, the per-record age slope of set size
   with a patient-clustered 95% CI (the manuscript's convention: top-coded ages
   dropped), the female-minus-male slope difference from one joint
   patient-clustered bootstrap, label count by band, and per-class coverage
   under the same global threshold.

It is a stratified description, not a sex-conditional guarantee: the
thresholds stay global, as in the paper.

    .venv/bin/python -I analysis/17_sex_stratified_check.py

Runs from outputs/cached_probabilities/ in well under a minute on a CPU.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PIPELINE_15 = ROOT / 'analysis' / '15_corrected_pipeline.py'
PUBLISHED_15 = ROOT / 'outputs' / 'dataset_validation' / '15_corrected_pipeline.json'
PTBXL_DB = ROOT / 'ptbxl_database.csv'
OUT_JSON = ROOT / 'outputs' / 'dataset_validation' / '17_sex_stratified_check.json'

HEADLINE_SEED = 42
HEADLINE_VARIANT = 'C_fully_corrected'
SEX_CODES = {0: 'male', 1: 'female'}      # PTB-XL coding of the `sex` field
RECEIPT_TOL = 1e-12


def load_pipeline_15():
    """Import the numbered script as a module; its module-level data load runs once."""
    spec = importlib.util.spec_from_file_location('pipeline15', PIPELINE_15)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_receipt(run: dict, published: dict) -> None:
    """The rebuilt headline must match the published one, or nothing below is trusted."""
    pub = published['seed42_variants'][HEADLINE_VARIANT]
    failures = []
    for band, value in pub['set_size_global'].items():
        if abs(run['set_size_global'][band] - value) > RECEIPT_TOL:
            failures.append(f'set_size_global[{band}]: {run["set_size_global"][band]} != {value}')
    key = 'per_record_drop_top'
    if abs(run['set_size_global_slope'][key] - pub['set_size_global_slope'][key]) > RECEIPT_TOL:
        failures.append(f'slope {run["set_size_global_slope"][key]} != '
                        f'{pub["set_size_global_slope"][key]}')
    if failures:
        sys.exit('RECEIPT FAILED, nothing written:\n  ' + '\n  '.join(failures))


def sex_of_test_records(ecg_ids: np.ndarray) -> np.ndarray:
    db = pd.read_csv(PTBXL_DB, usecols=['ecg_id', 'sex']).set_index('ecg_id')
    missing = np.setdiff1d(ecg_ids, db.index.values)
    if missing.size:
        sys.exit(f'{missing.size} TEST ecg_ids are absent from {PTBXL_DB.name}')
    sex = db.loc[ecg_ids, 'sex'].to_numpy()
    unknown = set(np.unique(sex)) - set(SEX_CODES)
    if unknown:
        sys.exit(f'unexpected sex codes {sorted(unknown)}')
    return sex.astype(int)


def joint_slope_difference(m15, a, v, patients, female, n_boot, seed) -> dict:
    """Female-minus-male per-decade slope, both slopes from the SAME patient resample."""
    uniq, inv = np.unique(patients, return_inverse=True)
    by_pat = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([by_pat[j] for j in rng.integers(0, len(uniq), len(uniq))])
        f = female[idx]
        draws[i] = (m15._ols_per_decade(a[idx][f], v[idx][f])
                    - m15._ols_per_decade(a[idx][~f], v[idx][~f]))
    point = (m15._ols_per_decade(a[female], v[female])
             - m15._ols_per_decade(a[~female], v[~female]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(female_minus_male=float(point), ci95=[float(lo), float(hi)],
                ci_excludes_zero=bool(lo > 0 or hi < 0), n_boot=n_boot)


def per_sex_summary(m15, run: dict, sex: np.ndarray) -> dict:
    sets = run['vectors']['sets_global']
    ss = run['vectors']['global_']
    y_test, a, pats = m15.y['test'], m15.age['test'], m15.pid['test']
    keep = a != m15.TOPCODE_AGE
    out = {}
    for code, name in SEX_CODES.items():
        s = sex == code
        k = s & keep
        bands = {b: dict(n_records=int((s & m).sum()),
                         mean_set_size=float(ss[s & m].mean()),
                         mean_label_count=float(y_test[s & m].sum(1).mean()))
                 for b, m in m15.bands_test.items()}
        coverage = {}
        for j, c in enumerate(m15.SUPER):
            pos = s & (y_test[:, j] == 1)
            boot = m15._cluster_bootstrap_coverage(sets[s, j].astype(float),
                                                   y_test[s, j], pats[s])
            coverage[c] = dict(coverage=float(sets[pos, j].mean()), n_test_pos=int(pos.sum()),
                               ci95=boot['ci95'])
        out[name] = dict(
            n_records=int(s.sum()), n_patients=int(np.unique(pats[s]).size),
            mean_age_excl_topcode=float(a[k].mean()), n_topcoded=int((s & ~keep).sum()),
            mean_set_size=float(ss[s].mean()),
            mean_label_count=float(y_test[s].sum(1).mean()),
            by_band=bands,
            set_size_slope_per_decade=m15._ols_per_decade(a[k], ss[k]),
            set_size_slope_boot=m15._cluster_bootstrap(a[k], ss[k], pats[k]),
            coverage_global=coverage,
        )
    female = sex == 1
    out['slope_difference'] = joint_slope_difference(
        m15, a[keep], ss[keep], pats[keep], female[keep], m15.N_BOOT, m15.BOOT_SEED)
    return out


def main() -> None:
    m15 = load_pipeline_15()
    run = m15.run_variant(m15.load_seed(HEADLINE_SEED), 'val', True)
    check_receipt(run, json.loads(PUBLISHED_15.read_text()))

    ecg_ids = np.load(m15.CACHE / 'split_index.npz')['ecg_id_test']
    sex = sex_of_test_records(ecg_ids)
    result = per_sex_summary(m15, run, sex)

    pats = m15.pid['test']
    mixed = sum(np.unique(sex[pats == p]).size > 1 for p in np.unique(pats))
    result['meta'] = dict(
        script='analysis/17_sex_stratified_check.py',
        source_run=f'15_corrected_pipeline.py, seed {HEADLINE_SEED}, {HEADLINE_VARIANT}',
        receipt='PASS: band means and slope equal 15_corrected_pipeline.json',
        sex_coding='PTB-XL sex field: 0 = male, 1 = female (binary, as recorded)',
        slope_convention='per-record OLS, top-coded ages (300) dropped, per decade',
        ci='patient-clustered percentile bootstrap, n_boot and seed as in analysis/15',
        thresholds='one global conformal threshold per class, not sex-conditional',
        test_patients_with_mixed_sex_codes=int(mixed),
    )
    OUT_JSON.write_text(json.dumps(result, indent=2))

    print(f'receipt PASS; wrote {OUT_JSON.relative_to(ROOT)}')
    print(f'{"":<8s}{"n":>6s}' + ''.join(f'{b:>8s}' for b in m15.BAND_NAMES) +
          f'{"slope":>9s}   95% CI')
    for name in SEX_CODES.values():
        r = result[name]
        ci = r['set_size_slope_boot']['ci95']
        print(f'{name:<8s}{r["n_records"]:>6d}' +
              ''.join(f'{r["by_band"][b]["mean_set_size"]:>8.2f}' for b in m15.BAND_NAMES) +
              f'{r["set_size_slope_per_decade"]:>+9.3f}   [{ci[0]:+.3f}, {ci[1]:+.3f}]')
    d = result['slope_difference']
    print(f'female - male slope {d["female_minus_male"]:+.3f} '
          f'[{d["ci95"][0]:+.3f}, {d["ci95"][1]:+.3f}]')
    for name in SEX_CODES.values():
        cov = result[name]['coverage_global']
        print(f'{name:<8s} coverage ' +
              '  '.join(f'{c} {v["coverage"]:.3f} [{v["ci95"][0]:.3f},{v["ci95"][1]:.3f}]'
                        for c, v in cov.items()))


if __name__ == '__main__':
    main()
