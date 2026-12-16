"""Figs. 5 and 6 (conformal sets, confound control) redrawn from the corrected pipeline.

make_fig456.py draws these two from the as-released run, whose Mondrian series was
produced by the defective quantile rule (it asserts the withdrawn 1.42/2.44/2.27/2.98
and the withdrawn +0.2106 slope). This script replaces them with variant
C_fully_corrected of outputs/dataset_validation/15_corrected_pipeline.json, the variant
Tables IV-VII quote, and drops the two withdrawn calibration-resampling panels in favour
of the clip-rate and per-class-coverage evidence the corrected text argues from.

Inputs:
  outputs/dataset_validation/15_corrected_pipeline.json   (everything conformal)
  outputs/dataset_validation/11_confound_and_trend_tests.json  (signal quality vs. age;
      unaffected by the quantile defect, so still authoritative)
Every number the text or a table also reports is asserted before drawing.

Usage: python make_fig_corrected.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
VAL = HERE.parents[1] / 'outputs' / 'dataset_validation'
FIG_DIR = HERE / 'figures'
TEXT_WIDTH_IN = 7.16
FONT_PT = 7
BANDS = ['<40', '40-65', '65-80', '80+']
BAND_LABELS = ['<40', '40–65', '65–80', '80+']
CLASSES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
GLOBAL_C, MONDRIAN_C = '#6fa8d6', '#c0392b'
VARIANT = 'C_fully_corrected'

plt.rcParams.update({'font.size': FONT_PT, 'axes.titlesize': FONT_PT, 'axes.labelsize': FONT_PT,
                     'xtick.labelsize': FONT_PT - 0.5, 'ytick.labelsize': FONT_PT - 0.5,
                     'legend.fontsize': FONT_PT - 0.5, 'axes.linewidth': 0.5,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.major.size': 2, 'ytick.major.size': 2, 'pdf.fonttype': 42,
                     'legend.frameon': False, 'legend.handlelength': 1.2, 'legend.borderaxespad': 0.2})

C = json.load(open(VAL / '15_corrected_pipeline.json'))
nb11 = json.load(open(VAL / '11_confound_and_trend_tests.json'))
V = C['seed42_variants'][VARIANT]
assert V['corrected'] and V['weight_split'] == 'val'


def panel_letter(ax, letter, dx=-0.24, dy=1.04):
    ax.text(dx, dy, f'({letter})', transform=ax.transAxes, fontweight='bold',
            fontsize=FONT_PT + 1, va='bottom', ha='left')


def save(fig, name):
    for _ in range(4):
        w = fig.get_tightbbox(fig.canvas.get_renderer()).width
        fig.set_size_inches(fig.get_figwidth() + TEXT_WIDTH_IN - w - 0.02, fig.get_figheight())
    fig.savefig(FIG_DIR / name, bbox_inches='tight', pad_inches=0.01)
    plt.close(fig)
    print('wrote', FIG_DIR / name)


def wilson(k, n, zc=1.959963984540054):
    """95% Wilson interval for a binomial proportion."""
    p, d = k / n, 1 + zc * zc / n
    c = (p + zc * zc / (2 * n)) / d
    h = zc * np.sqrt(p * (1 - p) / n + zc * zc / (4 * n * n)) / d
    return c - h, c + h


x = np.arange(4)

# =================================================== Fig. 5: conformal sets by age band
fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 1.42),
                         gridspec_kw=dict(wspace=0.42, left=0.06, right=0.99, top=0.88, bottom=0.17))

cis = C['band_mean_cis']
size = {s: np.array([cis[f'{s} |S|'][b]['mean'] for b in BANDS]) for s in ('global', 'mondrian')}
size_ci = {s: np.array([cis[f'{s} |S|'][b]['ci95'] for b in BANDS]) for s in ('global', 'mondrian')}
assert np.allclose(np.round(size['global'], 3), [1.296, 1.664, 2.129, 2.676])        # Table VII
assert np.allclose(np.round(size['mondrian'], 2), [4.07, 2.16, 2.09, 2.65])          # Table V
degen = V['mondrian_degenerate']
assert degen['<40'] == ['MI', 'STTC', 'HYP'] and not any(degen[b] for b in BANDS[1:])

ax = axes[0]
for off, s, c, lab in ((-0.2, 'global', GLOBAL_C, 'Global threshold'),
                       (0.2, 'mondrian', MONDRIAN_C, 'Mondrian (per band)')):
    err = np.abs(size_ci[s].T - size[s])
    ax.bar(x + off, size[s], 0.4, color=c, edgecolor='0.25', lw=0.25, label=lab,
           yerr=err, error_kw=dict(lw=0.6, capsize=1.5, capthick=0.6))
# The <40 Mondrian bar is not an estimate: 3 of its 5 cells have no finite quantile.
ax.bar([0.2], size['mondrian'][:1], 0.4, color='none', edgecolor='0.15', lw=0.4, hatch='////')
ax.bar([np.nan], [1], 0.4, color='none', edgecolor='0.15', lw=0.4, hatch='////',
       label='Band has infeasible cells')
ax.set_xticks(x); ax.set_xticklabels(BAND_LABELS)
ax.set_xlabel('Age band', labelpad=1); ax.set_ylabel('Mean set size (labels)', labelpad=1)
ax.set_ylim(0, 5.3)
ax.legend(loc='upper right', ncol=1, borderaxespad=0.1,
          fontsize=FONT_PT - 1, labelspacing=0.3)
panel_letter(ax, 'a', dx=-0.22)

ax = axes[1]
# Full-set coverage over the records that carry at least one superclass label --
# the definition Table IV and Section V-C quote. This panel used to plot the
# all-records variant, which counts the 40 unlabelled TEST records as covered and
# reads up to 1.0 point higher in the older bands, so figure and table disagreed.
rep = {'global': V['set_report_global'], 'mondrian': V['set_report_mondrian']}
cov = {s: 100 * np.array([rep[s][b]['full_cov_labelled'] for b in BANDS]) for s in rep}
cov_ci = {s: 100 * np.array([wilson(round(rep[s][b]['full_cov_labelled'] * rep[s][b]['n_labelled']),
                                   rep[s][b]['n_labelled']) for b in BANDS]) for s in rep}
assert np.allclose(np.round(cov['global'], 1), [88.7, 85.6, 86.1, 87.2])       # Table IV
assert np.allclose(np.round(cov['mondrian'], 1), [91.5, 89.2, 86.9, 81.9])     # Table IV
assert sum(rep['global'][b]['n_labelled'] for b in BANDS) == 2158
ax.axhline(90, color='0.45', ls='--', lw=0.6)
ax.text(-0.55, 90.3, '90%', ha='left', va='bottom', color='0.35')
for off, s, c, m in ((-0.1, 'global', GLOBAL_C, 'o'), (0.1, 'mondrian', MONDRIAN_C, 's')):
    err = np.abs(cov_ci[s].T - cov[s])
    ax.errorbar(x + off, cov[s], yerr=err, fmt=m + '-', color=c, ms=3, lw=0.8,
                elinewidth=0.6, capsize=1.5)
ax.set_xticks(x); ax.set_xticklabels(BAND_LABELS); ax.set_xlim(-0.6, 3.4)
ax.set_xlabel('Age band', labelpad=1); ax.set_ylabel('Full-set coverage (%)', labelpad=1)
ax.set_ylim(78, 96)
panel_letter(ax, 'b', dx=-0.22)

ax = axes[2]
# Replication on the raw, uncalibrated single InceptionTime1D under ONE global
# threshold per class -- the method the headline rests on. This panel used to
# show the per-band (Mondrian) scheme, whose <40 cells are infeasible on any
# basis, so it replicated the withdrawn method rather than the surviving one.
sb2 = C['second_basis']['global']
sb = sb2['by_band']
s1 = np.array([sb[b]['set_size'] for b in BANDS])
c1 = 100 * np.array([sb[b]['label_coverage'] for b in BANDS])
assert np.allclose(np.round(s1, 2), [1.44, 1.72, 2.15, 2.56])               # Section V-C text
assert np.allclose(np.round(c1, 1), [91.9, 88.8, 89.7, 90.6])
assert not sb2['degenerate_classes'] and np.all(np.diff(s1) > 0)
assert round(sb2['slope']['per_record_drop_top'], 3) == 0.201               # Section V-C text
ax.bar(x, s1, 0.55, color=GLOBAL_C, edgecolor='0.25', lw=0.25)
for i in range(4):
    ax.text(i, s1[i] + 0.06, f'{c1[i]:.1f}%', ha='center', va='bottom', fontsize=FONT_PT - 1)
ax.set_xticks(x); ax.set_xticklabels(BAND_LABELS); ax.set_ylim(0, 3.1)
ax.set_xlabel('Age band', labelpad=1); ax.set_ylabel('Mean set size (labels)', labelpad=1)
panel_letter(ax, 'c', dx=-0.22)
save(fig, 'fig_conformal.pdf')

# =================================================== Fig. 6: confound control and the guarantee
fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH_IN, 1.42),
                         gridspec_kw=dict(wspace=0.62, left=0.06, right=0.99, top=0.88, bottom=0.17,
                                          width_ratios=[1.1, 1.15, 0.95, 1.05]))

# (a) signal quality vs. age -- unaffected by the quantile defect, kept verbatim from nb11.
ax = axes[0]
assoc = nb11['age_vs_signal_quality']
n_band = np.array([V['set_report_global'][b]['n_records'] for b in BANDS], dtype=float)
assert n_band.tolist() == [284, 866, 708, 340] and n_band.sum() == 2198
for key, lab, c in (('snr_db', 'SNR', '#1f4e79'), ('wander_rms_mv', 'Wander', '#2e7d32'),
                    ('hf_rms_mv', 'HF', '#8e44ad'), ('sig_rms_mv', 'RMS', '0.35')):
    means = np.array([assoc[key]['band_means'][b] for b in BANDS])
    overall = float(means @ n_band / n_band.sum())      # band means are record means
    rho = assoc[key]['spearman_rho_vs_age']
    ax.plot(x, 100 * (means / overall - 1), 'o-', color=c, ms=2.5, lw=0.8,
            label=f'{lab} {rho:+.3f}'.replace('-', '\u2212'))
assert np.allclose([round(assoc[k]['spearman_rho_vs_age'], 3) for k in
                    ('wander_rms_mv', 'hf_rms_mv', 'sig_rms_mv')],
                   [0.069, 0.045, 0.121])                        # Section V-E text
ax.axhline(0, color='0.45', lw=0.5, ls='--')
ax.set_xticks(x); ax.set_xticklabels(BAND_LABELS)
ax.set_xlabel('Age band', labelpad=1); ax.set_ylabel('Vs. overall mean (%)', labelpad=1)
ax.set_ylim(-15, 56)
ax.legend(loc='upper left', ncol=2, fontsize=FONT_PT - 1, columnspacing=0.5, handlelength=0.9,
          handletextpad=0.3, title='Spearman $\\rho$ vs. age', title_fontsize=FONT_PT - 1)
panel_letter(ax, 'a', dx=-0.34)

# (b) age slopes, corrected.
ax = axes[1]
out = C['trend_tests']['outcomes']
keys = ['mondrian set size', 'global set size', 'per-record |p-y|']
assert set(keys) <= set(out), sorted(out)
dt = {k: out[k]['drop_top'] for k in keys}
assert np.isclose(round(dt['global set size']['beta'], 4), 0.2356)                      # Table VII
assert np.isclose(round(dt['global set size']['beta_adjusted_signal_quality'], 4), 0.2274)
assert dt['mondrian set size']['beta'] < 0                                             # Table VII
assert all(dt[k]['n'] == 2164 for k in keys)
ypos = np.arange(3)
for off, mk, se_k, c, lab in (
        (-0.22, 'beta', 'se', '#1f4e79', 'Age only'),
        (0.0, 'beta_adjusted_signal_quality', 'se', MONDRIAN_C, '+ quality'),
        (0.22, 'beta_adjusted_sq_and_label_count', 'se', '#2e7d32', '+ quality + labels')):
    b = [dt[k][mk] for k in keys]
    e = [1.96 * dt[k][se_k] for k in keys]
    ax.errorbar(b, ypos + off, xerr=e, fmt='o', color=c, ms=2.5, elinewidth=0.6,
                capsize=1.5, label=lab)
ax.axvline(0, color='0.45', lw=0.5, ls='--')
ax.set_yticks(ypos); ax.set_yticklabels(['Mondrian $|S|$', 'Global $|S|$', '$|p-y|$'])
ax.invert_yaxis(); ax.set_xlim(-0.34, 0.32)
ax.set_xlabel('Age slope per decade (OLS, 95% CI)', labelpad=1)
ax.legend(loc='lower right', fontsize=FONT_PT - 1, handletextpad=0.2)
panel_letter(ax, 'b', dx=-0.40)

# (c) how often the <40 Mondrian cells have no finite quantile at all.
ax = axes[2]
clip = C['resample_clip_rates']
assert clip['band'] == '<40' and clip['n_boot'] == 20000
rates = 100 * np.array([clip['degenerate_rate'][k] for k in ('MI', 'STTC', 'HYP')]
                       + [clip['at_least_one_degenerate'], clip['all_three_degenerate']])
assert np.allclose(np.round(rates, 1), [59.2, 59.1, 59.4, 91.0, 24.0])        # Section V-D text
lab = ['MI', 'STTC', 'HYP', '$\\geq$1', 'all 3']
cols = ['0.70', '0.70', '0.70', MONDRIAN_C, MONDRIAN_C]
ax.bar(np.arange(5), rates, 0.6, color=cols, edgecolor='0.25', lw=0.25)
for i, r in enumerate(rates):
    ax.text(i, r + 1.5, f'{r:.0f}', ha='center', va='bottom', fontsize=FONT_PT - 1)
ax.set_xticks(np.arange(5)); ax.set_xticklabels(lab, fontsize=FONT_PT - 1)
ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel('Under-40 calibration cell', labelpad=1)
ax.set_ylabel('No finite quantile (%)', labelpad=1)
panel_letter(ax, 'c', dx=-0.38)

# (d) what one global threshold actually guarantees, class by class.
ax = axes[3]
pool = C['coverage_audit']['pooled']['global']
assert C['coverage_audit']['target'] == 0.90
pc = 100 * np.array([pool[k]['coverage'] for k in CLASSES])
pci = 100 * np.array([pool[k]['ci95'] for k in CLASSES])
assert np.allclose(np.round(pc, 1), [91.2, 90.7, 88.9, 83.9, 88.5])        # Section V-D text
ax.axhline(90, color='0.45', ls='--', lw=0.6)
ax.text(-0.82, 89.7, '90%', ha='left', va='top', color='0.35')
below = ~np.array([pool[k]['covers_target'] for k in CLASSES])
assert below.tolist() == [False, False, False, True, False]                # only CD
ax.errorbar(np.arange(5)[~below], pc[~below], yerr=np.abs(pci[~below].T - pc[~below]),
            fmt='o', color=GLOBAL_C, ms=3, elinewidth=0.6, capsize=1.5)
ax.errorbar(np.arange(5)[below], pc[below], yerr=np.abs(pci[below].T - pc[below]),
            fmt='o', color=MONDRIAN_C, ms=3.5, elinewidth=0.7, capsize=1.5)
ax.set_xticks(np.arange(5)); ax.set_xticklabels(CLASSES, fontsize=FONT_PT - 1)
ax.set_xlim(-0.9, 4.5); ax.set_ylim(78, 96)
ax.set_xlabel('Superclass', labelpad=1)
ax.set_ylabel('Per-class coverage (%)', labelpad=1)
panel_letter(ax, 'd', dx=-0.34)
save(fig, 'fig_confound.pdf')
