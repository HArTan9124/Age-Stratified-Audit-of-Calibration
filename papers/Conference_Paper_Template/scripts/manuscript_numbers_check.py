"""Check the manuscript against the corrected pipeline's JSON.

The desk reject happened because the manuscript's numbers were validated
against code that shared the manuscript's defect. This script validates the
other direction: every corrected figure the manuscript quotes must appear in
`outputs/dataset_validation/15_corrected_pipeline.json`, and no withdrawn
figure may appear in the manuscript at all.

    .venv/bin/python -I papers/Conference_Paper_Template/scripts/manuscript_numbers_check.py

By default it checks the IEEE manuscript. `--tex A.tex B.tex ...` checks a
manuscript split over several files instead (the CMPB main text and its
supplement): a quoted figure may sit in any of them, and a withdrawn figure
may sit in none.

Exit status is 0 only when every check passes, so it can gate a submission.
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TEX = ROOT / 'papers' / 'Conference_Paper_Template' / 'Manuscript_IEEE_Conference.tex'
JSON = ROOT / 'outputs' / 'dataset_validation' / '15_corrected_pipeline.json'
# Tables I-III, Section V-B and Fig. 2 on VALIDATION weights; see analysis/16.
UPSTREAM = ROOT / 'outputs' / 'dataset_validation' / '16_upstream_validation_weights.json'
BANDS = ['<40', '40-65', '65-80', '80+']

# Figures withdrawn by ERRATUM.md. Any of these in the manuscript is a blocker:
# they are the published Mondrian headline and the slopes computed under the
# defective quantile.
WITHDRAWN = ['1.42', '2.98', '0.2106', '0.2413', '0.2491', '0.2605', '0.2688',
             '300 calibration resamples', 'oldest band contains too few',
             'oldest band has too few', 'inherits no tuning',
             # Section V-D quoted the defective per-class coverage for the
             # under-40 Mondrian cells. Under the valid rule those cells are
             # infeasible, so the class is always included and coverage is 100%.
             '60.0', '[36.0,82.4]', '[55.1,85.7]',
             # 15 Dec review. Ensemble weights fitted on the conformal
             # calibration split (the desk reject's second point):
             '0.3273', '0.3372', '0.3355', 'calibration-split macro-AUC',
             # Table II's "pre-calibration" exact-match, which no rule produces
             # (a temperature cannot move a decision at 0.5):
             '78.2', '66.3', '55.8', '43.2', 'pre-calibration',
             # NB08's blend: weights optimised on CALIBRATION, configuration
             # picked by TEST macro-AUC.
             '0.9269', 'optimized blend',
             # Section V-G's exact-match rho came from the conformal-set rule.
             '0.343',
             # leftover reasoning from the withdrawn per-band/resampling results
             'calibration draw', 'unusually permissive', 'imprecise',
             'count as covered']


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--tex', nargs='+', type=Path, default=[TEX],
                    help='manuscript file(s); default: the IEEE manuscript')
    files = [p.resolve() for p in ap.parse_args().tex]
    # Whitespace-normalised, so a figure split across a source line still counts.
    texts = {p: re.sub(r'\s+', ' ', p.read_text()) for p in files}
    tex = ' '.join(texts.values())
    d = json.loads(JSON.read_text())
    up = json.loads(UPSTREAM.read_text())['validation_weights']
    c = d['seed42_variants']['C_fully_corrected']
    cov, tt = d['coverage_audit'], d['trend_tests']['outcomes']
    ms = d['multiseed_corrected']

    checks: list[tuple[str, bool, str]] = []

    def has(label: str, text: str) -> None:
        """The manuscript must contain `text` verbatim."""
        checks.append((label, text in tex, text))

    def want(label: str, value: float, fmt: str = '%.3f') -> None:
        """The manuscript must contain `value`, formatted as the paper writes it."""
        text = fmt % value
        checks.append((label, text in tex, text))

    # --- the corrected headline, in the abstract, Section IV and Table V
    for b in BANDS:
        want(f'global |S| {b}', c['set_size_global'][b], '%.2f')
    want('global slope (per-record, drop-top)',
         c['set_size_global_slope']['per_record_drop_top'], '%.4f')
    want('global slope (band midpoint)', c['set_size_global_slope']['midpoint'], '%.4f')
    want('|S\\Y| slope', tt['global excess |S\\Y|']['drop_top']['beta'], '%.4f')
    want('under-40 Mondrian (infeasible)', c['set_size_mondrian']['<40'], '%.2f')
    # Table VIII carries no Mondrian row any more -- the per-band series measures
    # infeasibility, not a gradient -- so the manuscript states the reversal on the
    # band-midpoint convention, per seed and as a mean. That is what is checked.
    mond_mid = [ms[f'seed{s}_NB14']['set_size_mondrian_slope']['midpoint']
                for s in ('42', '1', '7', '13')]
    assert all(v < 0 for v in mond_mid), 'Mondrian midpoint slope is no longer negative'
    for seed, v in zip(('42', '1', '7', '13'), mond_mid):
        want(f'seed {seed} Mondrian midpoint slope', v, '%.4f')

    # --- the coverage caveat
    want('CD pooled coverage', cov['pooled']['global']['CD']['coverage'], '%.3f')
    want('CD CI low', cov['pooled']['global']['CD']['ci95'][0], '%.3f')
    want('CD CI high', cov['pooled']['global']['CD']['ci95'][1], '%.3f')
    want('NORM pooled coverage', cov['pooled']['global']['NORM']['coverage'], '%.3f')
    want('CD mean score, CAL', cov['exchangeability']['CD']['mean_score_cal'], '%.3f')
    want('CD mean score, TEST', cov['exchangeability']['CD']['mean_score_test'], '%.3f')

    # --- the under-40 Mondrian cells, as Section V-D now states them
    md = cov['by_band']['mondrian']['<40']
    want('under-40 Mondrian CD coverage', 100 * md['CD']['coverage'], '%.1f')
    for cls in ('STTC', 'HYP'):
        assert md[cls]['coverage'] == 1.0, f'{cls} under-40 is no longer unconditional'

    # --- Table VIII, recomputed
    for label, key in (('global set size', 'global set size'),
                       ('global excess', 'global excess |S\\Y|'),
                       ('per-record |p-y|', 'per-record |p-y|'),
                       ('exact-match', 'exact-match @0.5')):
        row = tt[key]
        for b in BANDS:
            want(f'{label} band {b}', row['band_means'][b], '%.3f')
        want(f'{label} adjusted',
             row['drop_top']['beta_adjusted_signal_quality'], '%.4f')

    # --- Table VII, the four fully reseeded runs
    for seed in ('42', '1', '7', '13'):
        v = ms[f'seed{seed}_NB14']
        for b in BANDS:
            want(f'seed {seed} |S| {b}', v['set_size_global'][b], '%.2f')
        want(f'seed {seed} midpoint slope', v['set_size_global_slope']['midpoint'], '%.4f')
        want(f'seed {seed} rho', v['set_size_global_rho'], '%.3f')

    # --- Section V-G: exact-match across seeds, on Table II's 0.5 rule
    em_rho = np.array([ms[f'seed{s}_NB14']['exact_match_rho'] for s in ('42', '1', '7', '13')])
    want('seed exact-match rho mean', em_rho.mean(), '%.3f')
    want('seed exact-match rho sd', em_rho.std(ddof=1), '\\pm%.3f')
    for s in ('42', '1', '7', '13'):
        e = [ms[f'seed{s}_NB14']['exact_match'][b] for b in BANDS]
        assert all(a > b for a, b in zip(e, e[1:])), f'seed {s} exact-match not monotone'

    # --- full-set coverage, labelled records (Table IV, Section V-C, Fig. 3b)
    for rule in ('global', 'mondrian'):
        for b in BANDS:
            want(f'{rule} full-set coverage {b}',
                 100 * c[f'set_report_{rule}'][b]['full_cov_labelled'], '%.1f\\%%')
    n_lab = sum(c['set_report_global'][b]['n_labelled'] for b in BANDS)
    has('labelled TEST records', f'{n_lab // 1000}{{,}}{n_lab % 1000:03d}')

    # --- the second probability basis, under one global threshold (Fig. 3c)
    sb = d['second_basis']['global']
    assert not sb['degenerate_classes']
    want('second basis |S| <40', sb['by_band']['<40']['set_size'], '%.2f')
    want('second basis |S| 80+', sb['by_band']['80+']['set_size'], '%.2f')
    want('second basis slope', sb['slope']['per_record_drop_top'], '%+.3f')

    # --- comorbidity: accounting share (V-C) and regression attenuation (V-E)
    dec = d['gradient_decomposition']
    want('comorbidity accounting share', 100 * dec['comorbidity_share_of_gradient'], '%.0f\\%%')
    want('|Y| slope', dec['n_labels']['slope']['per_record_drop_top'], '%+.3f')
    # V-C closes the identity |S| = |Y| + |S\Y| - missed, so the three printed terms add up
    want('missed-label slope', dec['missed']['slope']['per_record_drop_top'], '%.3f')
    want('false-positive slope', dec['false_positives']['slope']['per_record_drop_top'], '%+.3f')
    gss = tt['global set size']['drop_top']
    want('label-count attenuation', gss['attenuation_pct_sq_and_label_count'], '%.0f\\%%')
    exc = tt['global excess |S\\Y|']['drop_top']
    want('excess slope, label-count adjusted', exc['beta_adjusted_sq_and_label_count'], '%+.4f')

    # --- upstream of the conformal stage, on VALIDATION weights (analysis/16)
    def sgn(v: float) -> str:
        """Signed 4-dp number as the paper typesets it inside math mode."""
        return ('%+.4f' % v).replace('+-', '-')

    has('VALIDATION weights', '/'.join('%.4f' % v for v in up['weights'].values()))
    want('equal-weight vote, final members', up['equal_weight_macro_auc'], '%.4f')
    t1 = up['table_I']
    for k in ('macro_auc', 'fmax', 'macro_auprc'):
        want(f'T1 ensemble {k}', t1['ensemble'][k]['point'], '%.4f')
        has(f'T1 ensemble {k} CI', '[%.4f, %.4f]' % tuple(t1['ensemble'][k]['ci95']))
        has(f'T1 delta {k} CI', '[%s,%s]' % tuple(sgn(v) for v in t1['delta'][k]['ci95']))
    for cls, v in t1['per_class'].items():
        has(f'T1 {cls}', '%.4f [%.4f, %.4f]' % (v['point'], *v['ci95']))
    for b, v in up['table_II_auc'].items():
        has(f'T2 {b}', '%.4f [%.4f, %.4f]' % (v['point'], *v['ci95']))
    for b, v in up['table_III'].items():
        has(f'T3 {b}', '%.4f & %.4f & %.4f & $%s$ [$%s$, $%s$]' % (
            v['ece_uncal'], v['ece_global_temp'], v['ece_per_band_temp'],
            sgn(v['delta_perband_minus_global']), *(sgn(x) for x in v['delta_ci'])))
    vb = up['section_VB']
    for k in ('macro_ece_uncal', 'macro_ece_cal', 'errdet_auc_disagreement', 'errdet_auc_entropy'):
        has(f'V-B {k}', '$%.4f$ $[%.4f,%.4f]$' % (vb[k]['point'], *vb[k]['ci95']))
    assert vb['decision_changes_at_half'] == 0 and vb['n_decisions'] == 10990
    has('0.5 decisions unchanged', '10{,}990')
    eb = up['ece_band_slope']
    has('ECE band slope', '$%s$ [%.4f, %.4f]' % (sgn(eb['slope_per_decade']), *eb['ci95']))
    has('ECE band means', ' / '.join('%.3f' % eb['by_band'][b] for b in BANDS))
    want('youngest-band ECE, abstract', eb['by_band']['<40'], '$%.3f$')

    # --- the feasibility bound, stated as arithmetic
    checks.append(('feasibility bound n>=9 stated',
                   bool(re.search(r'nine positives|n\s*\\geq\s*9|n\s*>=\s*9', tex)),
                   'nine positives'))

    bad = [(w, w in tex) for w in WITHDRAWN]
    where = {w: [p.name for p, t in texts.items() if w in t] for w in WITHDRAWN}

    width = max(len(l) for l, _, _ in checks) + 2
    for p in files:
        print(f'manuscript : {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}')
    print(f'source     : {JSON.relative_to(ROOT)}\n')
    missing = [(l, t) for l, ok, t in checks if not ok]
    for label, ok, text in checks:
        if not ok:
            print(f'  MISSING  {label:<{width}s}expected "{text}"')
    print(f'{len(checks) - len(missing)}/{len(checks)} quoted figures found in the manuscript')

    present = [w for w, hit in bad if hit]
    for w in present:
        print(f'  WITHDRAWN FIGURE STILL PRESENT: "{w}" in {", ".join(where[w])}')
    print(f'{len(WITHDRAWN) - len(present)}/{len(WITHDRAWN)} withdrawn figures absent')

    ok = not missing and not present
    print('\n' + ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
