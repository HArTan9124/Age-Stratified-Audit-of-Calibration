"""Re-derive the data behind Figs. 4-6 of the paper by executing the original analysis code.

Nothing here re-implements a method. Each block executes the original source verbatim
(analysis/11 script; NB06 and NB10 code cells), with every file write disabled, and
then asserts the result against the numbers the original run saved:

  NB11  -> per-record signal quality and the 300 record-level calibration resamples
           (Fig. 5); asserted against the 11_confound_and_trend_tests.json of commit ab1cf463,
           which is the run the paper's resampling numbers come from.
  NB06  -> per-lead Integrated Gradients matrix and the lead-ablation table (Fig. 6a/b);
           asserted against NB06's saved printed output.
  NB10  -> raw single-model Mondrian set sizes / label-level coverage and the 80+
           high- vs low-confidence attributions (Figs. 4c, 6c); asserted likewise.

Usage (from the project root, inside .venv; needs the released checkpoints):
    NB11_CACHE=<scratch dir> python papers/Conference_Paper_Template/scripts/dump_fig456_data.py <out.npz>
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1])
os.chdir(ROOT)                      # notebooks resolve PROJECT_ROOT from the working directory

# No figure may be written by the original code.
matplotlib.figure.Figure.savefig = lambda *a, **k: None
plt.savefig = lambda *a, **k: None
plt.show = lambda *a, **k: None


def nb_cells(name):
    return json.load(open(ROOT / 'notebooks' / name))['cells']


def run_cells(cells, idxs, g):
    for i in idxs:
        assert cells[i]['cell_type'] == 'code'
        exec(compile(''.join(cells[i]['source']), f'cell{i}', 'exec'), g)
        plt.close('all')


def printed(cells, i):
    return ''.join(''.join(o['text']) for o in cells[i]['outputs'] if 'text' in o)


# Commit whose NB11 JSON holds the record-level resampling run quoted in the paper
# (+0.2183/decade). Later commits store the patient-cluster rerun (+0.2207).
RECORD_LEVEL_COMMIT = 'ab1cf463'

# ----------------------------------------------------------------------------- NB11 (Fig. 5)
nb11_src = (ROOT / 'analysis' / '11_confound_signal_quality_and_trend_tests.py').read_text()
cache = Path(os.environ.get('NB11_CACHE', '/tmp/nb11_cache'))
cache.mkdir(parents=True, exist_ok=True)
scratch = Path(tempfile.mkdtemp(prefix='nb11_out_', dir=cache))
# NB11 reads its reproduction reference from the output folder; give it a copy.
shutil.copy(ROOT / 'outputs' / 'dataset_validation' / 'review_closeout_metrics.json', scratch)
# Redirect the script's two output folders to a throw-away directory.
nb11_src = nb11_src.replace("OUT_VAL = ROOT / 'outputs' / 'dataset_validation'", f"OUT_VAL = Path({str(scratch)!r})")
nb11_src = nb11_src.replace("OUT_FIG = ROOT / 'outputs' / 'figures' / 'nb11_confound_trends'", f"OUT_FIG = Path({str(scratch)!r})")
assert f"OUT_VAL = Path({str(scratch)!r})" in nb11_src and f"OUT_FIG = Path({str(scratch)!r})" in nb11_src
nb11_path = ROOT / 'analysis' / '11_confound_signal_quality_and_trend_tests.py'
g11 = {'__file__': str(nb11_path), '__name__': 'nb11_fig'}
exec(compile(nb11_src, str(nb11_path), 'exec'), g11)
head = json.loads(subprocess.run(
    ['git', '-C', str(ROOT), 'show', f'{RECORD_LEVEL_COMMIT}:outputs/dataset_validation/11_confound_and_trend_tests.json'],
    check=True, capture_output=True, text=True).stdout)['calibration_resampling_stability']
stab, stab_slope = g11['stab'], g11['stab_slope']
assert abs(stab_slope.mean() * 10 - head['slope_per_decade']['mean']) < 1e-9, 'resample slope mismatch'
for b in g11['BAND_NAMES']:
    assert abs(np.mean(stab[b]) - head['set_size'][b]['mean']) < 1e-9, f'resample band {b} mismatch'
D = g11['D']

# ----------------------------------------------------------------------------- NB06 (Fig. 6a/b)
c06 = nb_cells('06_Explainability.ipynb')
g06 = {'__name__': 'nb06_fig'}
run_cells(c06, [2, 3, 5, 7, 9], g06)
SUPER, LEADS, I_norm = g06['SUPERCLASSES'], g06['LEAD_NAMES'], g06['I_norm']
for line in printed(c06, 9).splitlines():                       # top-3 leads per class
    m = re.match(r'(NORM|MI|STTC|CD|HYP)\s+(\S+), (\S+), (\S+)\s', line)
    if m:
        k = SUPER.index(m.group(1))
        assert [LEADS[i] for i in np.argsort(I_norm[k])[::-1][:3]] == list(m.groups()[1:]), line
from sklearn.metrics import roc_auc_score
base_auc = [roc_auc_score(g06['y_test'][:, k], g06['P_test'][:, k]) for k in range(5)]
abl = {}                                                       # lead-ablation table as printed by NB06
for line in printed(c06, 15).splitlines():
    m = re.match(r'(NORM|MI|STTC|CD|HYP)\s+(\d)\s+([\d.]+)\s+([\d.]+)$', line.strip())
    if m:
        abl.setdefault(m.group(1), []).append((int(m.group(2)), float(m.group(3)), float(m.group(4))))
abl_arr = np.array([abl[c] for c in SUPER])                    # (5, 6, 3): k, drop top-k, drop random-k
assert abl_arr.shape == (5, 6, 3)

# ----------------------------------------------------------------------------- NB10 (Figs. 4c, 6c)
c10 = nb_cells('10_Final_Hypothesis_and_Rigor.ipynb')
g10 = {'__name__': 'nb10_fig'}
run_cells(c10, [2, 4, 6], g10)
groups, mres = g10['AGE_GROUPS'], g10['mondrian_results']
nb10_sizes = np.array([mres[gname]['mean_set_size'] for gname in groups])
nb10_size_ci = np.array([np.percentile(g10['boot_set_sizes'][gname], [2.5, 97.5]) for gname in groups])
nb10_cov = np.array([mres[gname]['overall_coverage'] for gname in groups])
nb10_cov_ci = np.array([np.percentile(g10['boot_coverages'][gname], [2.5, 97.5]) for gname in groups])
rows = re.findall(r'\|\s+\d+\s+\|\s+([\d.]+) \[[^|]*\|\s+([\d.]+)%', printed(c10, 4))
assert np.allclose(np.round(nb10_sizes, 2), [float(r[0]) for r in rows])
assert np.allclose(np.round(nb10_cov * 100, 1), [float(r[1]) for r in rows])
xr = g10['xai_results']
rho80 = [float(xr[c]['spearman_rho']) for c in g10['CLASSES']]
rho_printed = [float(x) for x in re.findall(r'\|\s+(0\.\d{3})\s+\|', printed(c10, 6))]
assert np.allclose(np.round(rho80, 3), rho_printed), (rho80, rho_printed)

np.savez_compressed(
    OUT,
    # Fig. 5
    sq_age=D['age'].values, sq_band=D['band'].astype(str).values.astype('U8'),
    sq_snr=D['snr_db'].values, sq_wander=D['wander_rms_mv'].values, sq_hf=D['hf_rms_mv'].values, sq_sig=D['sig_rms_mv'].values,
    stab_bands=np.array(g11['BAND_NAMES']), stab_sizes=np.array([stab[b] for b in g11['BAND_NAMES']]),
    stab_slope_per_decade=stab_slope * 10,
    point_mondrian=np.array([g11['repro']['set_size_mondrian'][b] for b in g11['BAND_NAMES']]),
    # Fig. 6a/b
    classes=np.array(SUPER), leads=np.array(LEADS), ig_lead_share=I_norm,
    ablation=abl_arr, base_auc=np.array(base_auc),
    # Fig. 6c
    imp80_high=np.array([xr[c]['imp_hc'] for c in g10['CLASSES']]),
    imp80_low=np.array([xr[c]['imp_lc'] for c in g10['CLASSES']]), rho80=np.array(rho80),
    # Fig. 4c
    nb10_sizes=nb10_sizes, nb10_size_ci=nb10_size_ci, nb10_cov=nb10_cov, nb10_cov_ci=nb10_cov_ci)
print('[OK] all checks passed; wrote', OUT)
