"""Calibration composite (a)-(e) (Fig. 3 of the paper), drawn at print size, one font size.

Same data and the same methods as the original panels:
  (a)/(b) per-class reliability before/after per-class temperature scaling
          (NB05 reliability_fig: 15 equal-width bins, np.digitize right=False);
  (c)     reliability by age band after global T, pooled over the five classes
          (NB11 F1: right=True bins), titled with the band macro-ECE;
  (d)     macro-ECE by age band before/after scaling (NB11 values = Table IV);
  (e)     risk-coverage, deferring the highest ensemble-disagreement cases (NB05).

The ensemble is the VALIDATION-weighted one (weights 0.3287/0.3369/0.3343). The
first version of this script read NB05's arrays, whose weights were fitted on
the conformal calibration split -- the double use the desk reject objected to --
and asserted the CAL-weighted values. Its inputs now come from
analysis/16_upstream_validation_weights.py, and every drawn number is asserted
against that script's JSON, which itself reproduces the published CAL-weighted
values as a receipt before writing anything.

Usage: python make_fig4_calibration.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / 'figures' / 'fig4_calibration.pdf'
ARRAYS = ROOT / 'outputs' / 'dataset_validation' / '16_fig2_inputs.npz'
REF = json.loads((ROOT / 'outputs' / 'dataset_validation' /
                  '16_upstream_validation_weights.json').read_text())['validation_weights']
CLASSES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
MEMBERS = ['DualBranchECGNet', 'InceptionTime1D', 'ResNet1D101']
BANDS = ['<40', '40-65', '65-80', '80+']
M_BINS = 15
TEXT_WIDTH_IN = 7.16
FONT_PT = 7
BAR_C, LINE_C = '#6fa8d6', '#c0392b'

z = np.load(ARRAYS)
mem = z
y, age = z['y_test'], z['age_test']
p_unc, p_cal = z['p_ens_test'], z['p_test_c']
band_masks = [age < 40, (age >= 40) & (age < 65), (age >= 65) & (age < 80), age >= 80]
edges = np.linspace(0, 1, M_BINS + 1)
centers = (edges[:-1] + edges[1:]) / 2


def bin_index(p, right):
    return np.clip(np.digitize(p, edges, right=right) - 1, 0, M_BINS - 1)


def reliability(yk, pk, right):
    """Per-bin (confidence, observed frequency, count) and ECE."""
    idx = bin_index(pk, right)
    conf, acc, cnt = np.full(M_BINS, np.nan), np.full(M_BINS, np.nan), np.zeros(M_BINS)
    for b in range(M_BINS):
        m = idx == b
        if m.any():
            conf[b], acc[b], cnt[b] = pk[m].mean(), yk[m].mean(), m.sum()
    ok = cnt > 0
    return conf, acc, cnt, float(np.sum(cnt[ok] / len(pk) * np.abs(acc[ok] - conf[ok])))


def macro_ece(mask, P):
    return float(np.mean([reliability(y[mask, k], P[mask, k], right=True)[3] for k in range(5)]))


def macro_auc(Y, P):
    return float(np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in range(Y.shape[1])]))


# ---------------------------------------------------------------- numbers, checked against the paper
ece_unc = [reliability(y[:, k], p_unc[:, k], right=False)[3] for k in range(5)]
ece_cal = [reliability(y[:, k], p_cal[:, k], right=False)[3] for k in range(5)]
vb = REF['section_VB']
assert np.allclose(ece_unc, [vb['per_class_ece_uncal'][c] for c in CLASSES], atol=1e-7), ece_unc
assert np.allclose(ece_cal, [vb['per_class_ece_cal'][c] for c in CLASSES], atol=1e-7), ece_cal
assert abs(np.mean(ece_unc) - vb['macro_ece_uncal']['point']) < 1e-7                       # Sec. V-B
assert abs(np.mean(ece_cal) - vb['macro_ece_cal']['point']) < 1e-7
band_unc = [macro_ece(m, p_unc) for m in band_masks]
band_cal = [macro_ece(m, p_cal) for m in band_masks]
t3 = REF['table_III']
assert np.allclose(band_unc, [t3[b]['ece_uncal'] for b in BANDS], atol=1e-7), band_unc      # Table III
assert np.allclose(band_cal, [t3[b]['ece_global_temp'] for b in BANDS], atol=1e-7), band_cal

u_disag = np.stack([mem[f'{n}_p_test'] for n in MEMBERS]).std(0).mean(1)
pred_bin = (p_cal >= 0.5).astype(int)
correct = (pred_bin == y).all(1)
assert abs(roc_auc_score(~correct, u_disag) - vb['errdet_auc_disagreement']['point']) < 1e-9  # Sec. V-B
order = np.argsort(u_disag)
cov_grid = np.linspace(0.5, 1.0, 26)
auc_cov, acc_cov = [], []
for c in cov_grid:
    keep = order[:max(1, int(c * len(order)))]
    auc_cov.append(macro_auc(y[keep], p_cal[keep]))
    acc_cov.append(100 * (pred_bin[keep] == y[keep]).all(1).mean())

# ---------------------------------------------------------------- figure
plt.rcParams.update({'font.size': FONT_PT, 'axes.titlesize': FONT_PT, 'axes.labelsize': FONT_PT,
                     'xtick.labelsize': FONT_PT - 0.5, 'ytick.labelsize': FONT_PT - 0.5,
                     'legend.fontsize': FONT_PT - 0.5, 'axes.linewidth': 0.5,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.major.size': 2, 'ytick.major.size': 2, 'pdf.fonttype': 42})
fig = plt.figure(figsize=(TEXT_WIDTH_IN, 4.05))
outer = fig.add_gridspec(3, 1, left=0.055, right=0.985, top=0.965, bottom=0.075,
                         hspace=0.62, height_ratios=[1, 1, 1.1])


def draw_reliability(ax, conf, acc, cnt):
    ok = cnt > 0
    ax.plot([0, 1], [0, 1], ls='--', color='0.45', lw=0.6)
    ax.bar(centers[ok], acc[ok], width=1 / M_BINS, color=BAR_C, edgecolor='0.25', lw=0.25)
    ax.plot(conf[ok], acc[ok], 'o-', color=LINE_C, ms=1.6, lw=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0', '0.5', '1'])
    ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(['0', '0.5', '1'])


def panel_letter(ax, letter, note='', dx=-0.30):
    ax.text(dx, 1.13, f'({letter})', transform=ax.transAxes, fontweight='bold',
            fontsize=FONT_PT + 1, va='bottom', ha='left')
    if note:
        ax.annotate(note, xy=(dx, 1.13), xycoords='axes fraction', xytext=(15, 0),
                    textcoords='offset points', fontsize=FONT_PT, va='bottom', ha='left')


for row, (P, eces, letter, label) in enumerate([(p_unc, ece_unc, 'a', 'Uncalibrated'),
                                                (p_cal, ece_cal, 'b', 'After per-class temperature scaling')]):
    gs = outer[row].subgridspec(1, 5, wspace=0.10)
    for k, cls in enumerate(CLASSES):
        ax = fig.add_subplot(gs[k])
        conf, acc, cnt, _ = reliability(y[:, k], P[:, k], right=False)
        draw_reliability(ax, conf, acc, cnt)
        ax.set_title(f'{cls}: ECE {eces[k]:.3f}', pad=2)
        if k == 2:
            ax.set_xlabel('Predicted probability', labelpad=1)
        if k == 0:
            ax.set_ylabel('Observed freq.', labelpad=1)
            panel_letter(ax, letter, label)
        else:
            ax.tick_params(labelleft=False)

gs = outer[2].subgridspec(1, 3, wspace=0.30, width_ratios=[4.4, 1.55, 1.3])
gs_c = gs[0].subgridspec(1, 4, wspace=0.16)
for i, (b, m) in enumerate(zip(BANDS, band_masks)):
    ax = fig.add_subplot(gs_c[i])
    yy, pp = y[m].ravel(order='F'), p_cal[m].ravel(order='F')     # pool the five classes
    conf, acc, cnt, _ = reliability(yy, pp, right=True)
    draw_reliability(ax, conf, acc, cnt)
    ax.set_title(f'{b}: ECE {band_cal[i]:.3f}', pad=2)
    if i in (1, 2):
        ax.set_xlabel('Predicted prob.', labelpad=1)
    if i == 0:
        ax.set_ylabel('Observed freq.', labelpad=1)
        panel_letter(ax, 'c', 'By age band, after global $T$', dx=-0.36)
    else:
        ax.tick_params(labelleft=False)

ax = fig.add_subplot(gs[1])
x = np.arange(4)
ax.bar(x - 0.2, band_unc, 0.4, color='0.65', label='Uncal.')
ax.bar(x + 0.2, band_cal, 0.4, color=BAR_C, edgecolor='0.25', lw=0.25, label='Global $T$')
ax.set_xticks(x); ax.set_xticklabels(BANDS, fontsize=FONT_PT - 1)
ax.set_xlabel('Age band', labelpad=1); ax.set_ylabel('Macro-ECE', labelpad=1)
ax.legend(frameon=False, loc='upper left', handlelength=1.0, borderaxespad=0.1)
panel_letter(ax, 'd', dx=-0.42)

ax = fig.add_subplot(gs[2])
ax.plot(cov_grid * 100, auc_cov, 'o-', color='#1f4e79', ms=1.6, lw=0.8)
ax.set_xlabel('Coverage (%)', labelpad=1)
ax.set_ylabel('Macro-AUC', color='#1f4e79', labelpad=1)
ax2 = ax.twinx()
ax2.plot(cov_grid * 100, acc_cov, 's--', color='#2e7d32', ms=1.6, lw=0.8)
ax2.set_ylabel('Exact-match (%)', color='#2e7d32', labelpad=1)
ax2.tick_params(labelsize=FONT_PT - 0.5, width=0.5, length=2)
panel_letter(ax, 'e', dx=-0.42)

fig.savefig(OUT, bbox_inches='tight', pad_inches=0.01)
print('per-class ECE', np.round(ece_unc, 3), '->', np.round(ece_cal, 3))
print('band ECE', np.round(band_unc, 4), '->', np.round(band_cal, 4))
print('wrote', OUT)
