"""Check the manuscript against the corrected pipeline's JSON.

The desk reject happened because the manuscript's numbers were validated
against code that shared the manuscript's defect. This script validates the
other direction: every corrected figure the manuscript quotes must appear in
`outputs/dataset_validation/15_corrected_pipeline.json`, and no withdrawn
figure may appear in the manuscript at all.

    .venv/bin/python -I papers/Conference_Paper_Template/scripts/manuscript_numbers_check.py

Exit status is 0 only when every check passes, so it can gate a submission.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TEX = ROOT / 'papers' / 'Conference_Paper_Template' / 'Manuscript_IEEE_Conference.tex'
JSON = ROOT / 'outputs' / 'dataset_validation' / '15_corrected_pipeline.json'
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
             '60.0', '[36.0,82.4]', '[55.1,85.7]']


def main() -> int:
    tex = TEX.read_text()
    d = json.loads(JSON.read_text())
    c = d['seed42_variants']['C_fully_corrected']
    cov, tt = d['coverage_audit'], d['trend_tests']['outcomes']
    ms = d['multiseed_corrected']

    checks: list[tuple[str, bool, str]] = []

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

    # --- the feasibility bound, stated as arithmetic
    checks.append(('feasibility bound n>=9 stated',
                   bool(re.search(r'nine positives|n\s*\\geq\s*9|n\s*>=\s*9', tex)),
                   'nine positives'))

    bad = [(w, w in tex) for w in WITHDRAWN]

    width = max(len(l) for l, _, _ in checks) + 2
    print(f'manuscript : {TEX.relative_to(ROOT)}')
    print(f'source     : {JSON.relative_to(ROOT)}\n')
    missing = [(l, t) for l, ok, t in checks if not ok]
    for label, ok, text in checks:
        if not ok:
            print(f'  MISSING  {label:<{width}s}expected "{text}"')
    print(f'{len(checks) - len(missing)}/{len(checks)} quoted figures found in the manuscript')

    present = [w for w, hit in bad if hit]
    for w in present:
        print(f'  WITHDRAWN FIGURE STILL PRESENT: "{w}"')
    print(f'{len(WITHDRAWN) - len(present)}/{len(WITHDRAWN)} withdrawn figures absent')

    ok = not missing and not present
    print('\n' + ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
