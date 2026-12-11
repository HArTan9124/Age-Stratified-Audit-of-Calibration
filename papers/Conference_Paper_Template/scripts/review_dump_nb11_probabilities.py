"""Re-derive the seed-42 ensemble probabilities with NB11's own code and save them.

Executes analysis/11_confound_signal_quality_and_trend_tests.py verbatim up to (not
including) its reproduction check, i.e. member inference, AUC-weighted ensembling,
per-class temperature scaling and the global/Mondrian conformal thresholds, and dumps
the arrays the review checks and the redrawn Fig. 4 need.

Usage (from the project root, inside the project venv):
    NB11_CACHE=<cache dir> python papers/Conference_Paper_Template/scripts/review_dump_nb11_probabilities.py <out.npz>
NB11 caches member probabilities in NB11_CACHE/member_probs.npz; that file is reused
by make_fig4_calibration.py for the ensemble-disagreement score.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
NB11 = ROOT / 'analysis' / '11_confound_signal_quality_and_trend_tests.py'
STOP = '# ----------------------------------------------------------------------------- reproduction check'

out = Path(sys.argv[1])
src = NB11.read_text()
g = {'__file__': str(NB11), '__name__': 'nb11_partial'}
exec(compile(src[:src.index(STOP)], str(NB11), 'exec'), g)

np.savez_compressed(
    out,
    p_ens_cal=g['p_ens_cal'], p_ens_test=g['p_ens_test'],
    p_cal_c=g['p_cal_c'], p_test_c=g['p_test_c'], T=g['T'],
    y_cal=g['y_cal'], y_test=g['y_test'], age_cal=g['age_cal'], age_test=g['age_test'],
    global_thr=g['global_thr'],
    pid_cal=g['df_cal']['patient_id'].values, pid_test=g['df_test']['patient_id'].values,
    **{f'mthr_{i}': g['mondrian_thr'][b] for i, b in enumerate(g['BAND_NAMES'])})
print('weights', g['w'], 'T', g['T'], 'global_thr', np.round(g['global_thr'], 3))
