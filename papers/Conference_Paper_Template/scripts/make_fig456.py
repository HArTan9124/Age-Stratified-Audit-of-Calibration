"""Figs. 4-6 of the paper (conformal sets, confound control, explainability), print size.

WITHDRAWN for Figs. 4 and 5 (fig_conformal, fig_confound). Both plot the Mondrian series
that the defective conformal quantile produced, and this script still asserts those
numbers (1.42/2.44/2.27/2.98 and the +0.2106 slope), so it reproduces the figures as
released -- useful for the erratum, wrong for the manuscript. Those two now go to
figures/withdrawn/ so a re-run cannot clobber the corrected pair; make_fig_corrected.py
draws the versions the manuscript uses. Only the explainability figure here is current.

Each figure is one full-width row (7.16 in) at 7 pt, the size used for Figs. 1 and 3,
with panel letters that match the captions. Inputs:
  <fig456_data.npz>  written by dump_fig456_data.py (re-executed NB06/NB10/NB11 code);
  outputs/dataset_validation/review_closeout_metrics.json  (Table IV, Fig. 4a/b);
  outputs/dataset_validation/11_confound_and_trend_tests.json (Table V, Fig. 5a/b).
Every number that the text or a table also reports is asserted before drawing.

Usage: python make_fig456.py <fig456_data.npz>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parents[1]
VAL = HERE.parents[1] / 'outputs' / 'dataset_validation'
FIG_DIR = HERE / 'figures'
TEXT_WIDTH_IN = 7.16
FONT_PT = 7
BANDS = ['<40', '40-65', '65-80', '80+']
BAND_LABELS = ['<40', '40–65', '65–80', '80+']
GLOBAL_C, MONDRIAN_C = '#6fa8d6', '#c0392b'          # same pair as Fig. 3
CLASS_C = {'NORM': '#0072B2', 'MI': '#D55E00', 'STTC': '#009E73', 'CD': '#CC79A7', 'HYP': '#E69F00'}

z = np.load(sys.argv[1], allow_pickle=False)
closeout = json.load(open(VAL / 'review_closeout_metrics.json'))['mondrian_authoritative_nb05']['schemes']
nb11 = json.load(open(VAL / '11_confound_and_trend_tests.json'))

plt.rcParams.update({'font.size': FONT_PT, 'axes.titlesize': FONT_PT, 'axes.labelsize': FONT_PT,
                     'xtick.labelsize': FONT_PT - 0.5, 'ytick.labelsize': FONT_PT - 0.5,
                     'legend.fontsize': FONT_PT - 0.5, 'axes.linewidth': 0.5,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.major.size': 2, 'ytick.major.size': 2, 'pdf.fonttype': 42,
                     'legend.frameon': False, 'legend.handlelength': 1.2, 'legend.borderaxespad': 0.2})


def panel_letter(ax, letter, dx=-0.24, dy=1.04):
    ax.text(dx, dy, f'({letter})', transform=ax.transAxes, fontweight='bold',
            fontsize=FONT_PT + 1, va='bottom', ha='left')


def save(fig, name, withdrawn=False):
    # Shrink/grow the canvas until the tight bounding box is exactly the text width, so the
    # PDF is placed at 100% and the type prints at FONT_PT.
    for _ in range(4):
        w = fig.get_tightbbox(fig.canvas.get_renderer()).width
        fig.set_size_inches(fig.get_figwidth() + TEXT_WIDTH_IN - w - 0.02, fig.get_figheight())
    out = FIG_DIR / 'withdrawn' / name if withdrawn else FIG_DIR / name
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, bbox_inches='tight', pad_inches=0.01)
    plt.close(fig)
    print('WITHDRAWN, not used by the manuscript:' if withdrawn else 'wrote', out)


x = np.arange(4)

# =============================================================== Fig. 4: conformal sets by age
fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 1.42),
                         gridspec_kw=dict(wspace=0.42, left=0.06, right=0.99, top=0.88, bottom=0.17))
size = {s: np.array([closeout[s][b]['mean_set_size'] for b in BANDS]) for s in ('GLOBAL', 'MONDRIAN')}
size_ci = {s: np.array([closeout[s][b]['set_size_ci'] for b in BANDS]) for s in ('GLOBAL', 'MONDRIAN')}
cov = {s: 100 * np.array([closeout[s][b]['full_coverage'] for b in BANDS]) for s in ('GLOBAL', 'MONDRIAN')}
cov_ci = {s: 100 * np.array([closeout[s][b]['full_coverage_ci'] for b in BANDS]) for s in ('GLOBAL', 'MONDRIAN')}
assert np.allclose(np.round(size['GLOBAL'], 2), [1.32, 1.69, 2.17, 2.73])          # Table IV
assert np.allclose(np.round(size['MONDRIAN'], 2), [1.42, 2.44, 2.27, 2.98])
assert np.allclose(np.round(cov['GLOBAL'], 1), [89.1, 86.0, 86.9, 88.5])
assert np.allclose(np.round(cov['MONDRIAN'], 1), [89.1, 90.1, 89.1, 88.2])

ax = axes[0]
for off, s, c, lab in ((-0.2, 'GLOBAL', GLOBAL_C, 'Global threshold'), (0.2, 'MONDRIAN', MONDRIAN_C, 'Mondrian (per band)')):
    err = np.abs(size_ci[s].T - size[s])
    ax.bar(x + off, size[s], 0.4, color=c, edgecolor='0.25', lw=0.25, label=lab,
           yerr=err, error_kw=dict(lw=0.6, capsize=1.5, capthick=0.6))
ax.set_xticks(x); ax.set_xticklabels(BAND_LABELS)
ax.set_xlabel('Age band', labelpad=1); ax.set_ylabel('Mean set size (labels)', labelpad=1)
ax.set_ylim(0, 3.4); ax.legend(loc='upper left')
panel_letter(ax, 'a', dx=-0.22)

ax = axes[1]
ax.axhline(90, color='0.45', ls='--', lw=0.6)
ax.text(-0.55, 90.25, '90%', ha='left', va='bottom', color='0.35')
for off, s, c, m in ((-0.1, 'GLOBAL', GLOBAL_C, 'o'), (0.1, 'MONDRIAN', MONDRIAN_C, 's')):
    err = np.abs(cov_ci[s].T - cov[s])
    ax.errorbar(x + off, cov[s], yerr=err, fmt=m + '-', color=c, ms=3, lw=0.8, elinewidth=0.6, capsize=1.5)
ax.set_xticks(x); ax.set_xticklabels(BAND_LABELS); ax.set_xlim(-0.6, 3.4)
ax.set_xlabel('Age band', labelpad=1); ax.set_ylabel('Full-set coverage (%)', labelpad=1)
ax.set_ylim(82, 95)
panel_letter(ax, 'b', dx=-0.22)

ax = axes[2]
s1, ci1, c1, cci1 = z['nb10_sizes'], z['nb10_size_ci'], 100 * z['nb10_cov'], 100 * z['nb10_cov_ci']
assert np.allclose(np.round(s1, 2), [1.65, 2.20, 2.22, 2.31])                     # Section V-C text
assert np.isclose(round(c1.min(), 1), 88.2) and np.isclose(round(c1.max(), 1), 91.6)
ax.bar(x, s1, 0.55, color='0.70', edgecolor='0.25', lw=0.25,
       yerr=np.abs(ci1.T - s1), error_kw=dict(lw=0.6, capsize=1.5, capthick=0.6))
for i in range(4):
    ax.text(i, ci1[i, 1] + 0.06, f'{c1[i]:.1f}%', ha='center', va='bottom', fontsize=FONT_PT - 1)
ax.set_xticks(x); ax.set_xticklabels(BAND_LABELS); ax.set_ylim(0, 3.4)
ax.set_xlabel('Age band', labelpad=1); ax.set_ylabel('Mean set size (labels)', labelpad=1)
panel_letter(ax, 'c', dx=-0.22)
save(fig, 'fig_conformal.pdf', withdrawn=True)

# =============================================================== Fig. 5: confound control and stability
fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH_IN, 1.42),
                         gridspec_kw=dict(wspace=0.62, left=0.06, right=0.99, top=0.88, bottom=0.17,
                                          width_ratios=[1.1, 1.15, 1.05, 0.95]))
ax = axes[0]
assoc = nb11['age_vs_signal_quality']
band = z['sq_band']
for key, col, lab, c in (('snr_db', 'sq_snr', 'SNR', '#1f4e79'),
                         ('wander_rms_mv', 'sq_wander', 'Wander', '#2e7d32'),
                         ('hf_rms_mv', 'sq_hf', 'HF', '#8e44ad'),
                         ('sig_rms_mv', 'sq_sig', 'RMS', '0.35')):
    v = z[col]
    means = np.array([v[band == b].mean() for b in BANDS])
    assert np.allclose(means, [assoc[key]['band_means'][b] for b in BANDS], rtol=1e-6), key
    rho = assoc[key]['spearman_rho_vs_age']
    ax.plot(x, 100 * (means / v.mean() - 1), 'o-', color=c, ms=2.5, lw=0.8,
            label=f'{lab} {rho:+.3f}'.replace('-', '\u2212'))
ax.axhline(0, color='0.45', lw=0.5, ls='--')
ax.set_xticks(x); ax.set_xticklabels(BAND_LABELS)
ax.set_xlabel('Age band', labelpad=1); ax.set_ylabel('Vs. overall mean (%)', labelpad=1)
ax.set_ylim(-15, 56)
ax.legend(loc='upper left', ncol=2, fontsize=FONT_PT - 1, columnspacing=0.5, handlelength=0.9,
          handletextpad=0.3, title='Spearman $\\rho$ vs. age', title_fontsize=FONT_PT - 1)
panel_letter(ax, 'a', dx=-0.34)

ax = axes[1]
tt = nb11['trend_tests']
keys = ['conformal_set_size_mondrian', 'conformal_set_size_global', 'per_record_abs_calibration_error']
assert np.isclose(round(tt[keys[0]]['ols_unadjusted']['beta'], 4), 0.2106)       # Table V
assert np.isclose(round(tt[keys[0]]['ols_adjusted_signal_quality']['beta'], 4), 0.2057)
assert all(tt[k]['n'] - tt[k]['n_topcoded_excluded'] == 2164 for k in keys)
ypos = np.arange(3)
for off, mk, c, lab in ((-0.22, 'ols_unadjusted', '#1f4e79', 'Age only'),
                        (0.0, 'ols_adjusted_signal_quality', MONDRIAN_C, '+ quality'),
                        (0.22, 'ols_adjusted_sq_and_label_count', '#2e7d32', '+ quality + labels')):
    b = [tt[k][mk]['beta'] for k in keys]
    e = [1.96 * tt[k][mk]['se'] for k in keys]
    ax.errorbar(b, ypos + off, xerr=e, fmt='o', color=c, ms=2.5, elinewidth=0.6, capsize=1.5, label=lab)
ax.axvline(0, color='0.45', lw=0.5, ls='--')
ax.set_yticks(ypos); ax.set_yticklabels(['Mondrian $|S|$', 'Global $|S|$', '$|p-y|$'])
ax.invert_yaxis(); ax.set_xlim(-0.01, 0.32)
ax.set_xlabel('Age slope per decade (OLS, 95% CI)', labelpad=1)
ax.legend(loc='lower right', fontsize=FONT_PT - 1, handletextpad=0.2)
panel_letter(ax, 'b', dx=-0.40)

ax = axes[2]
stab, point = z['stab_sizes'], z['point_mondrian']
assert np.allclose(np.round(stab.mean(1), 2), [1.34, 2.31, 2.22, 2.66])          # Section V-E text
assert np.allclose(np.round(stab.std(1), 2), [0.09, 0.18, 0.14, 0.28])
ax.boxplot(list(stab), positions=x, widths=0.5, showfliers=False,
           medianprops=dict(color='k', lw=0.8), boxprops=dict(lw=0.5),
           whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
ax.plot(x, point, '*', color=MONDRIAN_C, ms=5, label='Full calibration split')
ax.set_xticks(x); ax.set_xticklabels(BAND_LABELS, fontsize=FONT_PT - 1); ax.set_ylim(1.0, 4.0)
ax.set_xlabel('Age band', labelpad=1); ax.set_ylabel('Mondrian set size', labelpad=1)
ax.legend(loc='upper left', handletextpad=0.2, fontsize=FONT_PT - 1)
panel_letter(ax, 'c', dx=-0.34)

ax = axes[3]
sl = z['stab_slope_per_decade']
assert len(sl) == 300 and (sl > 0).all() and np.isclose(round(sl.mean(), 3), 0.218)
assert np.allclose(np.round(np.percentile(sl, [2.5, 97.5]), 2), [0.12, 0.31], atol=0.011)
ax.hist(sl, bins=30, color=GLOBAL_C, edgecolor='0.25', lw=0.25)
ax.axvline(0, color='0.45', lw=0.5, ls='--')
ax.axvline(sl.mean(), color=MONDRIAN_C, lw=0.8)
ax.text(0.03, 0.97, f'mean {sl.mean():+.3f}\n{int((sl > 0).sum())}/{len(sl)} positive',
        transform=ax.transAxes, va='top', ha='left', fontsize=FONT_PT - 1)
ax.set_xlim(-0.02, 0.38); ax.set_ylim(0, 1.45 * ax.get_ylim()[1])
ax.set_xlabel('Set-size slope per decade', labelpad=1); ax.set_ylabel('Resamples', labelpad=1)
panel_letter(ax, 'd', dx=-0.34)
save(fig, 'fig_confound.pdf', withdrawn=True)

# =============================================================== Fig. 6: explainability
classes, leads = [str(c) for c in z['classes']], [str(l) for l in z['leads']]
fig = plt.figure(figsize=(TEXT_WIDTH_IN, 1.47))
outer = fig.add_gridspec(1, 3, left=0.05, right=0.99, top=0.88, bottom=0.2, wspace=0.55,
                         width_ratios=[2.5, 1.3, 1.25])
gs_a = outer[0].subgridspec(1, 2, wspace=0.04, width_ratios=[1, 0.03])
gs = [gs_a[0], gs_a[1], outer[1], outer[2]]

ax = fig.add_subplot(gs[0])
I = z['ig_lead_share']
im = ax.imshow(I, aspect='auto', cmap='magma', vmin=0.03, vmax=I.max())
for k in range(5):                                      # outline each class's three most-attributed leads
    for l in np.argsort(I[k])[::-1][:3]:
        ax.add_patch(Rectangle((l - 0.5, k - 0.5), 1, 1, fill=False, ec='#00e5ff', lw=0.9))
assert [leads[i] for i in np.argsort(I[4])[::-1][:3]] == ['aVL', 'aVF', 'V6']    # Section V-F text
ax.set_xticks(range(12)); ax.set_xticklabels(leads)
ax.set_yticks(range(5)); ax.set_yticklabels(classes)
ax.set_xlabel('Lead', labelpad=1)
ax.tick_params(length=0)
cax = fig.add_subplot(gs[1])
cb = fig.colorbar(im, cax=cax)
cb.set_label('Share of |IG|', labelpad=3); cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.4, length=1.5)
panel_letter(ax, 'a', dx=-0.12)

ax = fig.add_subplot(gs[2])
abl = z['ablation']                                     # (class, k, [k, drop top-k, drop random-k])
for kc, c in enumerate(classes):
    ax.plot(abl[kc, :, 0], abl[kc, :, 1] - abl[kc, :, 2], 'o-', color=CLASS_C[c], ms=2.2, lw=0.8, label=c)
ax.axhline(0, color='0.45', lw=0.5, ls='--')
ax.set_xticks(range(1, 7))
ax.set_xlabel('Leads removed ($k$)', labelpad=1)
ax.set_ylabel('Excess AUC drop', labelpad=1)
ax.legend(loc='upper left', ncol=3, columnspacing=0.5, handlelength=1.0, handletextpad=0.3,
          fontsize=FONT_PT - 1)
ax.set_ylim(-0.07, 0.25)
panel_letter(ax, 'b', dx=-0.30)

ax = fig.add_subplot(gs[3])
hi, lo, rho = 1e3 * z['imp80_high'], 1e3 * z['imp80_low'], z['rho80']
assert np.isclose(round(rho.min(), 3), 0.923) and np.isclose(round(rho.max(), 3), 0.993)   # Section V-F text
assert all(np.argmax(hi[k]) == np.argmax(lo[k]) for k in range(5))                        # identical top leads
lim = [0, 1.05 * max(hi.max(), lo.max())]
ax.plot(lim, lim, color='0.45', lw=0.5, ls='--')
for kc, c in enumerate(classes):
    ax.plot(hi[kc], lo[kc], 'o', color=CLASS_C[c], ms=2.2, label=f'{c} $\\rho$={rho[kc]:.2f}')
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal', adjustable='box')
ax.set_xlabel('High-confidence 80+ (|IG|$\\times10^{3}$)', labelpad=1)
ax.set_ylabel('Low-confidence 80+', labelpad=1)
ax.legend(loc='upper left', fontsize=FONT_PT - 1.5, handletextpad=0.1, labelspacing=0.15)
panel_letter(ax, 'c', dx=-0.42)
save(fig, 'fig_explainability.pdf')
