"""Corrected downstream pipeline, and the before/after against the submitted run.

Addresses the three defects an external code review found in the released
code, and isolates what each one contributes, so the correction notice can
attribute the change in the headline rather than just assert it.

    A  as submitted     weights on CALIBRATION, clipped conformal quantile
    B  quantile fixed   weights on CALIBRATION, valid conformal quantile
    C  fully corrected  weights on VALIDATION,  valid conformal quantile

A is reproduced here only as the baseline to diff against; `analysis/lib/conformal.py`
is never used for it.

Exact-match is scored at a single decision rule (0.5) everywhere, which is what
Section IV says the age audit uses. The released code used three different rules
under that one name: 0.5 in Table II's column and Table VI, NB03's
validation-tuned per-class thresholds in Table II's footnote, and the global
conformal threshold in analysis/13:280 and analysis/14.

Runs from the cached probabilities in outputs/cached_probabilities/, so it needs
no checkpoints and no GPU, and finishes in seconds. Those arrays were exported by
the script recorded in outputs/cached_probabilities/PROVENANCE.json and carry
reproduction receipts proving they reproduce the submitted numbers bit-exactly.

    .venv/bin/python -I analysis/15_corrected_pipeline.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import ks_2samp, kruskal, spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent / 'lib'))
import calibration as CAL  # noqa: E402
import conformal as C  # noqa: E402
import decisions as D  # noqa: E402
from regress import ols  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / 'outputs' / 'cached_probabilities'
OUT_VAL = ROOT / 'outputs' / 'dataset_validation'
# analysis/11 caches the per-record signal-quality covariates it derives from the
# raw/filtered pair. Table VIII's adjusted column needs them; without the cache
# the trend tests still run and that column is reported as unavailable rather
# than silently dropped.
NB11_CACHE = Path(os.environ.get('NB11_CACHE', ROOT / 'outputs' / 'nb11_cache'))
OUT_VAL.mkdir(parents=True, exist_ok=True)

SUPER = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
ORDER = ['DualBranchECGNet', 'InceptionTime1D', 'ResNet1D101']
NC, ALPHA, EPS = 5, 0.10, 1e-6
BAND_NAMES = ['<40', '40-65', '65-80', '80+']
BAND_MID = np.array([32.5, 52.5, 72.5, 85.0])
SEEDS = [42, 1, 7, 13]


# ----------------------------------------------------------------------- data
ix = np.load(CACHE / 'split_index.npz')
y = {k: ix[f'y_{k}'].astype(np.float64) for k in ('val', 'cal', 'test')}
age = {k: ix[f'age_{k}'].astype(np.float64) for k in ('val', 'cal', 'test')}
pid = {k: ix[f'patient_id_{k}'] for k in ('val', 'cal', 'test')}

# PTB-XL codes every age above 89 as the sentinel 300. A per-record regression
# that keeps them puts 34 TEST records 210 years from the next highest age, which
# drags the fit flat; dropping them is what the manuscript says it does. Both are
# reported below, never mixed across a before/after comparison.
TOPCODE_AGE = 300.0
N_BOOT = 2000
BOOT_SEED = 20261211


def bands(a: np.ndarray) -> dict[str, np.ndarray]:
    return {'<40': a < 40, '40-65': (a >= 40) & (a < 65),
            '65-80': (a >= 65) & (a < 80), '80+': a >= 80}


bands_cal, bands_test = bands(age['cal']), bands(age['test'])


def load_seed(seed: int) -> dict:
    d = np.load(CACHE / f'probs_seed{seed:02d}.npz')
    return {m: {k: d[f'p_{k}_{m}'] for k in ('val', 'cal', 'test')} for m in ORDER}


def nb13_members(seed: int, store: dict) -> dict:
    """NB13 reseeded only the anchor; the other two stay at seed 42."""
    return {m: (store[seed][m] if m == 'InceptionTime1D' else store[42][m]) for m in ORDER}


# ------------------------------------------------------------------ pipeline
def macro_auc(Y, P):
    return float(np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in range(NC)]))


def logit(p):
    return np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS))


def fit_temperature(z, yk):
    def nll(T):
        p = np.clip(1.0 / (1.0 + np.exp(-z / T)), 1e-7, 1 - 1e-7)
        return -np.mean(yk * np.log(p) + (1 - yk) * np.log(1 - p))

    return float(minimize_scalar(nll, bounds=(0.25, 5.0), method='bounded').x)


def thresholds_as_submitted(p_cal, y_cal):
    """VERBATIM the released rule, clipping defect included. Baseline A only."""
    thr = np.zeros(NC)
    for k in range(NC):
        s = 1.0 - p_cal[y_cal[:, k] == 1, k]
        n = len(s)
        if n == 0:
            thr[k] = 0.0
            continue
        thr[k] = 1.0 - np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n),
                                   method='higher')
    return thr


# ------------------------------------------------------------------- gradients
def _ols_per_decade(a: np.ndarray, v: np.ndarray) -> float:
    """OLS slope of v on age, expressed per decade."""
    return float(np.polyfit(a, v, 1)[0] * 10.0)


def _cluster_bootstrap(a: np.ndarray, v: np.ndarray, patients: np.ndarray,
                       n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Percentile CI for the OLS slope, resampling PATIENTS not records.

    PTB-XL gives some patients several ECGs (228 of the 1904 TEST patients), so
    records are not independent and a record-level bootstrap understates the
    interval. Resampling whole patients is the correct unit and is what
    B. Mathunjwa's `cluster_ci` does, so the two runs are comparable.
    """
    uniq, inv = np.unique(patients, return_inverse=True)
    by_pat = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([by_pat[j] for j in pick])
        draws[i] = _ols_per_decade(a[idx], v[idx])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(ci95=[float(lo), float(hi)], n_boot=n_boot,
                n_patients=int(len(uniq)), n_records=int(len(a)),
                n_patients_multi=int(sum(len(g) > 1 for g in by_pat)))


def bootstrap_mc_spread(a, v, patients, n_boot=1000, n_seeds=25) -> dict:
    """How much the bootstrap INTERVAL itself moves with the random seed.

    A percentile interval from 1000 draws is a noisy estimate of an interval, and
    comparing one computed at 1000 draws against one computed at 20,000 will show
    a difference that is pure Monte Carlo. That mistake was made here once: the
    independent re-run's upper bound was reported as lying outside our spread and
    therefore evidence of a method difference, when the spread it was compared
    against was the narrower one. Re-running at the SAME n_boot settled it.

    Any cross-implementation comparison of an interval has to quote this.
    """
    los, his = [], []
    for seed in range(n_seeds):
        r = _cluster_bootstrap(a, v, patients, n_boot=n_boot, seed=seed)
        los.append(r['ci95'][0])
        his.append(r['ci95'][1])
    return dict(n_boot=n_boot, n_seeds=n_seeds,
                lower_range=[float(min(los)), float(max(los))],
                upper_range=[float(min(his)), float(max(his))])


def slopes(v: np.ndarray, *, bootstrap: bool = False) -> dict:
    """The age gradient of a per-record quantity, under every convention in play.

    Three different estimators have been called "the slope" across the
    manuscript, the released code and the independent re-run, and they do not
    agree:

      midpoint              OLS on the four band means against the band
                            midpoints (32.5/52.5/72.5/85). Four points, equally
                            weighted regardless of band size. This is what
                            analysis/13 and analysis/14 computed.
      per_record_all        OLS on every TEST record, age=300 sentinels included.
                            This is the re-run's `ols_slope`.
      per_record_drop_top   OLS on every TEST record except the 34 top-coded
                            ones. This is what the manuscript's Table V footnote
                            and Section IV describe.

    `per_record_all` is roughly 2.4x smaller than `per_record_drop_top` because
    the sentinel pulls the fit flat, so quoting one as the "after" of the other
    manufactures a collapse that is pure convention. Every number carries its n
    and its label here for exactly that reason.
    """
    a = age['test']
    keep = a != TOPCODE_AGE
    out = {
        'midpoint': float(np.polyfit(BAND_MID,
                                     [v[bands_test[b]].mean() for b in BAND_NAMES],
                                     1)[0] * 10.0),
        'midpoint_n_points': len(BAND_NAMES),
        'per_record_all': _ols_per_decade(a, v),
        'per_record_all_n': int(a.size),
        'per_record_drop_top': _ols_per_decade(a[keep], v[keep]),
        'per_record_drop_top_n': int(keep.sum()),
        'n_topcoded_dropped': int((~keep).sum()),
        'units': 'per decade of age',
        'manuscript_convention': 'per_record_drop_top',
        'rerun_convention': 'per_record_all',
    }
    if bootstrap:
        out['per_record_all_boot'] = _cluster_bootstrap(a, v, pid['test'])
        out['per_record_drop_top_boot'] = _cluster_bootstrap(a[keep], v[keep],
                                                             pid['test'][keep])
        # the interval's own Monte-Carlo spread, at the re-run's n_boot
        out['mc_check'] = bootstrap_mc_spread(a, v, pid['test'], n_boot=1000)
    return out


def _cluster_bootstrap_mean(v: np.ndarray, patients: np.ndarray,
                            n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> list[float]:
    """Percentile CI for a plain mean, resampling PATIENTS not records.

    The released per-band intervals in the manuscript's conformal table were
    record-level. That understates them: 228 of the 1904 TEST patients contribute
    more than one ECG, and within a band the repeats are the same patient's.
    Every interval reported from here on uses the same unit as the slope
    intervals, so a band mean and the slope through the band means cannot be
    quoted from two different resampling schemes.
    """
    uniq, inv = np.unique(patients, return_inverse=True)
    by_pat = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([by_pat[j] for j in pick])
        draws[i] = v[idx].mean()
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(lo), float(hi)]


def band_mean_cis(vectors: dict) -> dict:
    """Patient-clustered 95% CI for every band mean the paper tabulates."""
    out = {}
    for name, v in (('global |S|', vectors['global_']),
                    ('mondrian |S|', vectors['mondrian']),
                    ('exact-match @0.5', vectors['exact'])):
        out[name] = {b: dict(mean=float(v[m].mean()),
                             ci95=_cluster_bootstrap_mean(v[m], pid['test'][m]),
                             n_records=int(m.sum()),
                             n_patients=int(np.unique(pid['test'][m]).size))
                     for b, m in bands_test.items()}
    out['_note'] = ('patient-clustered percentile CIs, same unit and n_boot as the '
                    'slope intervals; the released table used record-level ones')
    return out


def exact_match_rules(members: dict) -> dict:
    """Exact-match accuracy per band under each of the three rules, named.

    The manuscript's Table II column is the fixed 0.5 rule, and its footnote
    quotes 78.2/66.3/55.8/43.2 as the same quantity "pre-calibration". It cannot
    be: thresholding at 0.5 is invariant to per-class temperature scaling, which
    is strictly monotone and maps 0.5 to 0.5, so the calibrated and uncalibrated
    figures are identical to the digit -- computed both ways here. The nearest
    rule that gets near the footnote is per-class thresholds tuned on VALIDATION
    for F1, which is a different rule and is reported as one. Both the erratum
    and the response letter quote those tuned figures, so they need a source of
    truth in this file rather than a remembered number.
    """
    w = np.array([macro_auc(y['val'], members[m]['val']) for m in ORDER])
    w = w / w.sum()

    def ens(split):
        return sum(w[i] * members[m][split] for i, m in enumerate(ORDER))

    p_cal, p_val, p_test = ens('cal'), ens('val'), ens('test')
    z = logit(p_cal)
    T = np.array([fit_temperature(z[:, k], y['cal'][:, k]) for k in range(NC)])
    pt_cal = 1.0 / (1.0 + np.exp(-logit(p_test) / T))
    pv_cal = 1.0 / (1.0 + np.exp(-logit(p_val) / T))

    grid = np.arange(0.05, 0.96, 0.01)
    tuned = np.empty(NC)
    for k in range(NC):
        f1 = []
        for th in grid:
            d = (pv_cal[:, k] >= th).astype(int)
            tp = float((d * y['val'][:, k]).sum())
            f1.append(0.0 if tp == 0 else 2 * tp / (d.sum() + y['val'][:, k].sum()))
        tuned[k] = float(grid[int(np.argmax(f1))])

    def by_band(e):
        return {b: float(e[m].mean()) for b, m in bands_test.items()}

    e_half_cal = D.exact_match(pt_cal, y['test'], D.FIXED_HALF).astype(float)
    e_half_raw = D.exact_match(p_test, y['test'], D.FIXED_HALF).astype(float)
    e_tuned = D.exact_match(pt_cal, y['test'], D.TUNED, thresholds=tuned).astype(float)
    return dict(
        fixed_half_calibrated=by_band(e_half_cal),
        fixed_half_uncalibrated=by_band(e_half_raw),
        max_absdiff_half_cal_vs_raw=float(np.abs(e_half_cal - e_half_raw).max()),
        validation_tuned=by_band(e_tuned),
        validation_tuned_thresholds={c: float(tuned[k]) for k, c in enumerate(SUPER)},
        footnote_as_published={'<40': 0.782, '40-65': 0.663, '65-80': 0.558, '80+': 0.432},
        _note=('fixed 0.5 is provably identical before and after temperature scaling; '
               'the published footnote matches no rule computed here'))


def second_basis(members: dict) -> dict:
    """The per-band scheme on the RAW, UNCALIBRATED single InceptionTime1D.

    The manuscript offers this as a second probability basis, reporting
    1.65/2.20/2.22/2.31 -- monotone -- under "a global-quantile fallback for any
    cell under 10 positives". Two things have to be said about it now.

    First, those numbers came from the released arithmetic, so they carry the
    off-by-one and are recomputed here.

    Second, and the reason this function reports both policies side by side: the
    `<40` MI, STTC and HYP cells hold 8 calibration positives whatever the
    probability basis is, because the basis does not change the split or the
    labels. So this replication never tested the youngest band's thresholds; it
    tested the fallback policy. Substituting the global quantile there makes the
    band small and the trend monotone; reporting the cells as infeasible, which
    is what they are at alpha=0.10, makes it the largest band and reverses the
    trend. The basis is a replication of everything except the one cell that
    decides the sign.

    So the replication the manuscript can stand on is the third policy here,
    `global`: one threshold per class fitted on the whole calibration split, as
    the headline uses. No cell is small at that level (the smallest class has
    126 positives), so it replicates the surviving claim rather than a fallback.
    """
    p_cal = members['InceptionTime1D']['cal']
    p_test = members['InceptionTime1D']['test']
    g = C.per_class_thresholds(p_cal, y['cal'], ALPHA, class_names=SUPER, group='global')

    out = {'_note': second_basis.__doc__.strip().splitlines()[0],
           'basis': 'raw uncalibrated InceptionTime1D, seed 42',
           'infeasible_cells': {}}

    sets = (p_test >= g.thresholds).astype(int)
    rep = {}
    for b, mask_t in bands_test.items():
        r = C.evaluate_sets(sets[mask_t], y['test'][mask_t], class_names=SUPER, group=b).__dict__
        rep[b] = dict(set_size=r['set_size'],
                      label_coverage=float(1.0 - r['missed_set_size'] / r['n_labels']),
                      full_cov_all=r['full_cov_all'], full_cov_labelled=r['full_cov_labelled'])
    ss = sets.sum(1).astype(float)
    out['global'] = dict(by_band=rep, slope=slopes(ss),
                         spearman_rho=float(spearmanr(age['test'], ss)[0]),
                         degenerate_classes=g.degenerate_classes)

    for policy in ('global_fallback', 'infeasible'):
        ss = np.zeros(len(p_test))
        rep = {}
        for b, mask_t in bands_test.items():
            mask_c = bands_cal[b]
            ts = C.per_class_thresholds(p_cal[mask_c], y['cal'][mask_c], ALPHA,
                                        class_names=SUPER, group=b)
            thr = ts.thresholds.copy()
            if policy == 'global_fallback':
                bad = ~np.isfinite(thr)
                thr[bad] = g.thresholds[bad]
            out['infeasible_cells'][b] = ts.degenerate_classes
            ss[mask_t] = (p_test[mask_t] >= thr).sum(1)
            r = C.evaluate_sets((p_test[mask_t] >= thr).astype(int), y['test'][mask_t],
                                class_names=SUPER, group=b).__dict__
            rep[b] = dict(set_size=r['set_size'],
                          label_coverage=float(1.0 - r['missed_set_size'] / r['n_labels']),
                          full_cov_all=r['full_cov_all'])
        out[policy] = dict(by_band=rep, slope=slopes(ss))
    return out


def run_variant(members: dict, weight_split: str, corrected: bool) -> dict:
    """One end-to-end downstream run.

    weight_split: 'cal' reproduces the released choice, 'val' is the fix for
    defect 3 -- the weights must not be fitted on the split that also fits the
    temperatures and the conformal quantiles.
    """
    aucs = np.array([macro_auc(y[weight_split], members[m][weight_split]) for m in ORDER])
    w = aucs / aucs.sum()

    def ens(split):
        return sum(w[i] * members[m][split] for i, m in enumerate(ORDER))

    p_cal, p_test = ens('cal'), ens('test')
    p_test_uncal = p_test
    z_cal, z_test = logit(p_cal), logit(p_test)
    T = np.array([fit_temperature(z_cal[:, k], y['cal'][:, k]) for k in range(NC)])
    pc = 1.0 / (1.0 + np.exp(-z_cal / T))
    pt = 1.0 / (1.0 + np.exp(-z_test / T))

    if corrected:
        g = C.per_class_thresholds(pc, y['cal'], ALPHA, class_names=SUPER, group='global')
        g_thr, g_cells = g.thresholds, g
        m_sets = {b: C.per_class_thresholds(pc[bands_cal[b]], y['cal'][bands_cal[b]],
                                            ALPHA, class_names=SUPER, group=b)
                  for b in BAND_NAMES}
        m_thr = {b: m_sets[b].thresholds for b in BAND_NAMES}
    else:
        g_thr, g_cells, m_sets = thresholds_as_submitted(pc, y['cal']), None, None
        m_thr = {b: thresholds_as_submitted(pc[bands_cal[b]], y['cal'][bands_cal[b]])
                 for b in BAND_NAMES}

    sets_g = (pt >= g_thr).astype(np.int8)
    sets_m = np.zeros_like(sets_g)
    for b, mask in bands_test.items():
        sets_m[mask] = (pt[mask] >= m_thr[b]).astype(np.int8)
    ss_g = sets_g.sum(1).astype(float)
    ss_m = sets_m.sum(1).astype(float)

    # ONE decision rule for exact-match, everywhere, and it says which one.
    exact = D.exact_match(pt, y['test'], D.FIXED_HALF).astype(float)

    def by_band(v):
        return {b: float(v[m].mean()) for b, m in bands_test.items()}


    return dict(
        weight_split=weight_split, corrected=corrected,
        weights={m: float(w[i]) for i, m in enumerate(ORDER)},
        temperature={c: float(T[k]) for k, c in enumerate(SUPER)},
        macro_auc_test=macro_auc(y['test'], p_test),
        set_size_global=by_band(ss_g), set_size_global_slope=slopes(ss_g),
        set_size_mondrian=by_band(ss_m), set_size_mondrian_slope=slopes(ss_m),
        set_report_global={b: C.evaluate_sets((pt[bands_test[b]] >= g_thr).astype(int),
                                              y['test'][bands_test[b]],
                                              class_names=SUPER, group=b).__dict__
                           for b in BAND_NAMES},
        set_report_mondrian={b: C.evaluate_sets((pt[bands_test[b]] >= m_thr[b]).astype(int),
                                                y['test'][bands_test[b]],
                                                class_names=SUPER, group=b).__dict__
                             for b in BAND_NAMES},
        ece_n_bins=CAL.DEFAULT_N_BINS,
        ece_uncal={b: CAL.macro_ece(y['test'][bands_test[b]], p_test_uncal[bands_test[b]],
                                    group=b).value for b in BAND_NAMES},
        ece_cal={b: CAL.macro_ece(y['test'][bands_test[b]], pt[bands_test[b]],
                                  group=b).value for b in BAND_NAMES},
        exact_match=by_band(exact), exact_match_slope=slopes(exact),
        exact_match_overall=float(exact.mean()),
        exact_match_rho=float(spearmanr(age['test'], exact)[0]),
        set_size_global_rho=float(spearmanr(age['test'], ss_g)[0]),
        set_size_mondrian_rho=float(spearmanr(age['test'], ss_m)[0]),
        mondrian_degenerate={b: (m_sets[b].degenerate_classes if m_sets else [])
                             for b in BAND_NAMES},
        mondrian_min_set_size={b: (m_sets[b].min_set_size if m_sets else 0)
                               for b in BAND_NAMES},
        global_degenerate=(g_cells.degenerate_classes if g_cells else []),
        # per-record vectors, for the clustered bootstrap; popped before the JSON dump
        vectors=dict(global_=ss_g, mondrian=ss_m, exact=exact,
                     sets_global=sets_g, sets_mondrian=sets_m, p_cal=pc, p_test=pt))


# ------------------------------------------------- isolating the small-cell rule
def small_cell_table(members: dict) -> dict:
    """What the `<40` small-cell rule alone is worth, with everything else fixed.

    The audit note first argued this from NB10's 1.65 -> 2.31 figures, which was
    confounded: that comparison also swapped the ensemble for a single
    uncalibrated InceptionTime1D and used linear-interpolated `np.quantile`, so
    three things moved at once and most of the gap was the model. B. Mathunjwa
    pointed this out on 11 Dec 2026 and supplied the controlled design used here.

    The ensemble, temperatures and weights are held fixed, the correct order
    statistic is used in every feasible cell, and the ONLY thing that varies is
    what the three degenerate `<40` cells do:

        clip    substitute max(scores), i.e. the released defect
        global  fall back to that class's global threshold (NB10's stated rule)
        valid   +inf, i.e. always include the class -- the honest answer

    Clip and global fallback land in nearly the same place; only the valid rule
    reverses the direction of the reported gradient. That is the cleaner
    statement of the methodological point, and it is the one to publish.
    """
    aucs = np.array([macro_auc(y['val'], members[m]['val']) for m in ORDER])
    w = aucs / aucs.sum()
    ens = lambda sp: sum(w[i] * members[m][sp] for i, m in enumerate(ORDER))
    z_cal, z_test = logit(ens('cal')), logit(ens('test'))
    T = np.array([fit_temperature(z_cal[:, k], y['cal'][:, k]) for k in range(NC)])
    pc = 1.0 / (1.0 + np.exp(-z_cal / T))
    pt = 1.0 / (1.0 + np.exp(-z_test / T))

    g_thr = C.per_class_thresholds(pc, y['cal'], ALPHA, class_names=SUPER).thresholds

    def band_thr(mask, mode):
        ts = C.per_class_thresholds(pc[mask], y['cal'][mask], ALPHA, class_names=SUPER)
        thr = ts.thresholds.copy()
        for k, cell in enumerate(ts.cells):
            if not cell.degenerate:
                continue
            if mode == 'clip':
                sc = 1.0 - pc[mask][y['cal'][mask][:, k] == 1, k]
                thr[k] = 1.0 - sc.max() if sc.size else 0.0
            elif mode == 'global':
                thr[k] = g_thr[k]
            # mode == 'valid' keeps -inf
        return thr

    out = {}
    for mode in ('clip', 'global', 'valid'):
        sizes = {b: float((pt[bands_test[b]] >= band_thr(bands_cal[b], mode)).sum(1).mean())
                 for b in BAND_NAMES}
        out[mode] = dict(set_size=sizes,
                         pct_80plus_vs_under40=round(100 * (sizes['80+'] / sizes['<40'] - 1), 1))
    out['_note'] = ('ensemble, weights and temperatures identical across rows; correct '
                    'order statistic in every feasible cell; only the three degenerate '
                    '<40 cells (MI, STTC, HYP) differ')
    return out


def resample_clip_rates(n_boot: int = 20000) -> dict:
    """How often the released stability check actually hit the clip.

    The abstract claimed the age gradient "persists across 300 calibration
    resamples". The audit note said every resample must clip, since a bootstrap
    of 8 positives still draws 8. That was wrong: the loop at analysis/11:450
    resamples each band's RECORDS, so the number of positives in a cell varies
    from draw to draw and a cell is degenerate only when it happens to draw
    fewer than 9.

    So the check is not uniformly invalid -- it is invalid in about 59% of draws
    per cell, with at least one of the three degenerate in ~90%. The conclusion
    is unchanged, because the check reused the defective quantile function and
    therefore could not have detected the problem in any draw; but the claim to
    retract is "the stability check reused the defective quantile and cannot
    support this", not "every resample clipped".
    """
    yb = y['cal'][bands_cal['<40']]
    n = len(yb)
    rng = np.random.default_rng(BOOT_SEED)
    cls = ['MI', 'STTC', 'HYP']
    hits = {c: 0 for c in cls}
    at_least_one = all_three = 0
    for _ in range(n_boot):
        ys = yb[rng.integers(0, n, n)]
        bad = [c for c in cls
               if C.conformal_quantile(np.zeros(int(ys[:, SUPER.index(c)].sum())),
                                       ALPHA).degenerate]
        for c in bad:
            hits[c] += 1
        at_least_one += bool(bad)
        all_three += len(bad) == 3
    return dict(n_boot=n_boot, band='<40', n_records_resampled=n,
                degenerate_rate={c: round(hits[c] / n_boot, 4) for c in cls},
                at_least_one_degenerate=round(at_least_one / n_boot, 4),
                all_three_degenerate=round(all_three / n_boot, 4),
                resampling_unit='records within the band (as analysis/11:450 does)')


def _leaves(o, prefix=''):
    """Every scalar in a nested structure, keyed by its path."""
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, f'{prefix}/{k}')
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from _leaves(v, f'{prefix}[{i}]')
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield prefix, float(o)


def decompose_gradient(members: dict) -> dict:
    """Split the surviving global |S| gradient into comorbidity and model error.

    |S| = |Y| + |S \\ Y| - |Y \\ S| exactly, so the age gradient of |S| splits the
    same way. It matters here because mean |Y| is itself strongly age-dependent
    -- 1.09 labels per record in the `<40` band against 1.50 in `80+` -- so a set
    that is larger for an older patient is partly just covering more diagnoses.
    About 31% of the global |S| gradient is that comorbidity term and carries no
    information about the model at all.

    The claim survives on the false-positive term, which rises on its own. But it
    has to be STATED on that term: "prediction sets grow with age" invites the
    reading "the model is less certain about older patients", and a third of the
    effect is that older patients have more wrong with them.
    """
    aucs = np.array([macro_auc(y['val'], members[m]['val']) for m in ORDER])
    w = aucs / aucs.sum()
    ens = lambda sp: sum(w[i] * members[m][sp] for i, m in enumerate(ORDER))
    z_cal, z_test = logit(ens('cal')), logit(ens('test'))
    T = np.array([fit_temperature(z_cal[:, k], y['cal'][:, k]) for k in range(NC)])
    pc = 1.0 / (1.0 + np.exp(-z_cal / T))
    pt = 1.0 / (1.0 + np.exp(-z_test / T))
    thr = C.per_class_thresholds(pc, y['cal'], ALPHA, class_names=SUPER).thresholds

    # Per-record, so every term carries the same estimator as the headline
    # slope. The first version of this function fitted the four band means
    # against the band midpoints, which made the comorbidity share a ratio of
    # two midpoint slopes (0.0785 / 0.2547) while the paper quoted the
    # per-record drop-top-coded slope (0.2356) for |S|. The share was therefore
    # stated against a denominator the paper never used.
    S = (pt >= thr).astype(int)
    Yt = y['test'].astype(int)
    per_record = {
        'set_size': S.sum(1).astype(float),                  # |S|
        'n_labels': Yt.sum(1).astype(float),                 # |Y|
        'false_positives': (S & ~Yt).sum(1).astype(float),   # |S \ Y|
        'missed': (Yt & ~S).sum(1).astype(float),            # |Y \ S|
    }
    # |S| = |Y| + |S\Y| - |Y\S| holds record by record, so it holds for the
    # slopes too. Asserted rather than assumed: if it ever fails, the terms are
    # not a decomposition of the quantity being reported.
    assert np.array_equal(
        per_record['set_size'],
        per_record['n_labels'] + per_record['false_positives'] - per_record['missed'])

    HEADLINE = 'per_record_drop_top'   # the manuscript's estimator
    out = {}
    for k, v in per_record.items():
        sl = slopes(v, bootstrap=k in ('set_size', 'false_positives'))
        out[k] = dict(by_band={b: float(v[bands_test[b]].mean()) for b in BAND_NAMES},
                      slope=sl,
                      midpoint_slope=sl['midpoint'])
    out['slope_identity_check'] = dict(
        lhs_set_size=out['set_size']['slope'][HEADLINE],
        rhs_labels_plus_fp_minus_missed=(out['n_labels']['slope'][HEADLINE]
                                         + out['false_positives']['slope'][HEADLINE]
                                         - out['missed']['slope'][HEADLINE]),
        max_absdiff=abs(out['set_size']['slope'][HEADLINE]
                        - (out['n_labels']['slope'][HEADLINE]
                           + out['false_positives']['slope'][HEADLINE]
                           - out['missed']['slope'][HEADLINE])))
    out['estimator'] = HEADLINE
    out['comorbidity_share_of_gradient'] = round(
        out['n_labels']['slope'][HEADLINE] / out['set_size']['slope'][HEADLINE], 4)
    out['comorbidity_share_sensitivity'] = {
        conv: round(out['n_labels']['slope'][conv] / out['set_size']['slope'][conv], 4)
        for conv in ('per_record_drop_top', 'per_record_all', 'midpoint')}
    out['_note'] = ('|S| = |Y| + |S\\Y| - |Y\\S|; the |Y| term is age-dependent and '
                    'is not model uncertainty. State the age claim on |S\\Y|. '
                    'Every slope here is per-record under the three conventions, '
                    'and comorbidity_share_of_gradient uses ' + HEADLINE + '.')
    return out


def _cluster_bootstrap_coverage(hit: np.ndarray, pos: np.ndarray, patients: np.ndarray,
                                n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Patient-clustered percentile CI for a conditional coverage rate.

    `hit` and `pos` are per-record 0/1 over the same records: the rate is
    hit[pos].mean(), i.e. P(class in S | class is a true label). Resampling has
    to be over patients, as everywhere else in this file, because a patient's
    repeat ECGs are not independent draws. A resample that happens to contain no
    positive at all is skipped rather than counted as 0 or 1.
    """
    uniq, inv = np.unique(patients, return_inverse=True)
    by_pat = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([by_pat[j] for j in pick])
        m = pos[idx].astype(bool)
        if m.any():
            draws.append(hit[idx][m].mean())
    d = np.asarray(draws)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(ci95=[float(lo), float(hi)], se=float(d.std(ddof=1)),
                n_usable_draws=int(d.size))


def _age_of_positives(split: str, pos: np.ndarray) -> dict:
    """Mean age of a class's positives in one split, sentinel excluded and counted."""
    a = age[split][pos]
    finite = a[a != TOPCODE_AGE]
    return {f'mean_age_{split}_pos_excl_topcode': float(finite.mean()) if finite.size else None,
            f'n_topcoded_{split}_pos': int((a == TOPCODE_AGE).sum())}


def coverage_audit(variant: dict) -> dict:
    """Per-class coverage under one global threshold, and the CD exchangeability check.

    Split conformal at alpha guarantees MARGINAL coverage, pooled over classes
    and records. It does not promise that every class, or every age band, is
    covered at 1-alpha. Reporting only the mean set size hides which classes pay
    for the guarantee. This is B. Mathunjwa's point (b): a single global
    threshold buys a valid average and uneven per-class sensitivity.

    Coverage here is per-class sensitivity, P(k in S | y_k = 1), which is the
    event the guarantee is written on. Denominators are test positives, so a
    class with few positives in a band carries a wide interval; both are
    reported, and no rate is read without its n.
    """
    target = 1.0 - ALPHA
    v = variant['vectors']
    yt, pats = y['test'], pid['test']
    out = {'target': target, 'pooled': {}, 'by_band': {}, 'below_target': []}

    for rule, sets in (('global', v['sets_global']), ('mondrian', v['sets_mondrian'])):
        out['pooled'][rule] = {}
        for k, c in enumerate(SUPER):
            pos, hit = yt[:, k], sets[:, k]
            n = int(pos.sum())
            rate = float(hit[pos.astype(bool)].mean())
            boot = _cluster_bootstrap_coverage(hit.astype(float), pos, pats)
            # z against the target, on the clustered SE and on the binomial one,
            # because the two disagree and the binomial is the optimistic bound.
            se_bin = float(np.sqrt(target * ALPHA / n))
            out['pooled'][rule][c] = dict(
                coverage=rate, n_test_pos=n, ci95=boot['ci95'],
                se_clustered=boot['se'], se_binomial=se_bin,
                z_clustered=float((rate - target) / boot['se']) if boot['se'] > 0 else None,
                z_binomial=float((rate - target) / se_bin),
                covers_target=bool(boot['ci95'][0] <= target <= boot['ci95'][1]))
            if boot['ci95'][1] < target:
                out['below_target'].append(
                    dict(rule=rule, scope='pooled', band='all', cls=c,
                         coverage=rate, n=n, ci95=boot['ci95']))

        out['by_band'][rule] = {}
        for b, mask in bands_test.items():
            row = {}
            for k, c in enumerate(SUPER):
                pos, hit = yt[mask][:, k], sets[mask][:, k]
                n = int(pos.sum())
                if n == 0:
                    row[c] = dict(coverage=None, n_test_pos=0)
                    continue
                rate = float(hit[pos.astype(bool)].mean())
                row[c] = dict(coverage=rate, n_test_pos=n)
                if rate < target:
                    out['below_target'].append(
                        dict(rule=rule, scope='band', band=b, cls=c,
                             coverage=rate, n=n, ci95=None))
            out['by_band'][rule][b] = row

    # --- is CAL -> TEST exchangeable for the class that misses target?
    #
    # Conformal validity assumes the calibration and test non-conformity scores
    # are exchangeable. If they are not, the quantile is fitted to a different
    # distribution than it is applied to, and coverage can miss the target
    # without any coding defect. The scores are 1 - p over the true positives.
    ex = {}
    for k, c in enumerate(SUPER):
        s_cal = 1.0 - v['p_cal'][y['cal'][:, k].astype(bool), k]
        s_tst = 1.0 - v['p_test'][yt[:, k].astype(bool), k]
        ks = ks_2samp(s_cal, s_tst)
        ex[c] = dict(
            n_cal_pos=int(s_cal.size), n_test_pos=int(s_tst.size),
            mean_score_cal=float(s_cal.mean()), mean_score_test=float(s_tst.mean()),
            median_score_cal=float(np.median(s_cal)), median_score_test=float(np.median(s_tst)),
            ks_statistic=float(ks.statistic), ks_pvalue=float(ks.pvalue),
            # Mean age EXCLUDING the age=300 sentinel. Including it makes a class
            # whose positives are older look younger-or-older at random, because a
            # single sentinel moves the mean by (300 - age)/n. The sentinel count
            # is reported beside it so the exclusion is visible, not silent.
            **_age_of_positives('cal', y['cal'][:, k].astype(bool)),
            **_age_of_positives('test', yt[:, k].astype(bool)),
            band_share_cal={b: float(y['cal'][m][:, k].sum() / max(y['cal'][:, k].sum(), 1))
                            for b, m in bands_cal.items()},
            band_share_test={b: float(yt[m][:, k].sum() / max(yt[:, k].sum(), 1))
                             for b, m in bands_test.items()})
    out['exchangeability'] = ex
    out['_note'] = (
        'coverage is per-class sensitivity P(k in S | y_k = 1); CIs are '
        'patient-clustered percentile intervals, same unit and n_boot as every '
        'other interval here. Scores are 1 - p over true positives, the same '
        'non-conformity used to set the thresholds. No multiplicity correction '
        'is applied across the 5 classes x 4 bands; the flags are descriptive.')
    return out


def trend_tests(variant: dict) -> dict:
    """Table VIII's trend statistics, recomputed on the corrected run.

    The published Table VIII was computed on the defective set sizes, and
    `analysis/11` still reproduces those on purpose (its `trend_tests` block
    carries `rule='conformal_thresholds_as_released (defective)'`). This is the
    same battery on the corrected per-record outcomes: Kruskal-Wallis across the
    four bands, Spearman against continuous age, and a per-record OLS slope per
    decade with HC0 robust SEs, unadjusted and adjusted for acquisition quality.

    The Mondrian row is computed but should not be quoted as a trend: three of
    its under-40 cells are infeasible, so its band means are not comparable
    across bands. It is kept here only so the sign reversal can be cited.
    """
    v = variant['vectors']
    a = age['test']
    keep = a != TOPCODE_AGE

    # Covariates, if analysis/11 has cached them. Rows are in TEST order; the age
    # column is asserted against our own, so a stale or re-ordered cache cannot
    # be silently joined to the wrong records.
    covs, cov_status = None, 'unavailable'
    cov_f = NB11_CACHE / 'per_record_outcomes.csv'
    if cov_f.exists():
        import pandas as pd
        df = pd.read_csv(cov_f)
        if len(df) == len(a) and np.allclose(df['age'].values, a):
            covs = df
            cov_status = f'loaded from {cov_f}'
        else:
            cov_status = f'REJECTED: {cov_f} does not align with the TEST split'

    yt = y['test']
    sets_g = v['sets_global']
    outcomes = {
        'global set size': v['global_'],
        'global excess |S\\Y|': (sets_g * (1 - yt)).sum(1).astype(float),
        'per-record |p-y|': np.abs(v['p_test'] - yt).mean(1),
        'exact-match @0.5': v['exact'],
        'mondrian set size': v['mondrian'],
    }

    out = {'covariates': cov_status, 'outcomes': {}}
    for label, vec in outcomes.items():
        groups = [vec[m] for m in bands_test.values()]
        h, p_kw = kruskal(*groups)
        rho, p_rho = spearmanr(a, vec)
        row = dict(
            band_means={b: float(vec[m].mean()) for b, m in bands_test.items()},
            kruskal_h=float(h), kruskal_p=float(p_kw),
            spearman_rho=float(rho), spearman_p=float(p_rho))
        for tag, mask in (('drop_top', keep), ('all_records', np.ones(len(a), bool))):
            fit = ols(vec[mask], [a[mask] / 10.0], ['age_per_decade'])['age_per_decade']
            entry = dict(n=int(mask.sum()), beta=fit['beta'], se=fit['se'], p=fit['p'])
            if covs is not None:
                cnames = ['snr_db', 'wander_rms_mv', 'hf_rms_mv', 'flat_leads']
                adj = ols(vec[mask], [a[mask] / 10.0] + [covs[c].values[mask] for c in cnames],
                          ['age_per_decade'] + cnames)['age_per_decade']
                entry['beta_adjusted_signal_quality'] = adj['beta']
                entry['p_adjusted_signal_quality'] = adj['p']
                entry['attenuation_pct'] = float(100 * (1 - adj['beta'] / fit['beta']))
                # Table VIII's footnote also quotes the slope after additionally
                # adjusting for the record's true label count. Comorbidity may lie
                # on the path from age to set size, so this is attenuation after
                # adjustment for label count, not removal of a confound.
                adj2 = ols(vec[mask],
                           [a[mask] / 10.0] + [covs[c].values[mask] for c in cnames]
                           + [covs['n_labels'].values[mask]],
                           ['age_per_decade'] + cnames + ['n_labels'])['age_per_decade']
                entry['beta_adjusted_sq_and_label_count'] = adj2['beta']
                entry['p_adjusted_sq_and_label_count'] = adj2['p']
                entry['attenuation_pct_sq_and_label_count'] = float(
                    100 * (1 - adj2['beta'] / fit['beta']))
            row[tag] = entry
        out['outcomes'][label] = row
    out['_note'] = (
        'OLS is per record with HC0 robust SEs; drop_top excludes the 34 '
        'age=300 sentinels, which is the convention the manuscript states. '
        'The mondrian row is reported for the sign reversal only: its under-40 '
        'band contains three infeasible cells, so its band means are not '
        'comparable across bands.')
    return out


def topcode_census() -> dict:
    """Where the top-coded records sit, band by band.

    PTB-XL codes every age above 89 as 300, so all of them fall in `80+` by
    construction: dropping them for the OLS removes 10% of that band and none
    of the other three. The band means, Kruskal-Wallis and Spearman keep every
    record, so the reported `80+` mean and the reported slope are computed on
    different row sets. That is defensible -- a band does not need an exact age,
    a regression on age does -- but it has to be visible, which is what this
    table is for.
    """
    out = {}
    for split in ('cal', 'test'):
        a = age[split]
        bands_ = bands(a)
        out[split] = {
            b: dict(n=int(bands_[b].sum()),
                    n_topcoded=int(((a == TOPCODE_AGE) & bands_[b]).sum()),
                    pct_of_band=round(100.0 * ((a == TOPCODE_AGE) & bands_[b]).sum()
                                      / max(int(bands_[b].sum()), 1), 2),
                    age_min=float(a[bands_[b]].min()),
                    age_max_excluding_topcode=float(
                        a[bands_[b] & (a != TOPCODE_AGE)].max())
                    if (bands_[b] & (a != TOPCODE_AGE)).any() else None)
            for b in BAND_NAMES}
        out[split]['total_topcoded'] = int((a == TOPCODE_AGE).sum())
    out['_note'] = ('age == 300 is PTB-XL\'s sentinel for "older than 89", so every '
                    'top-coded record is in 80+ and the drop-top-coded OLS removes '
                    '10% of that band only. Bands / Kruskal-Wallis / Spearman keep '
                    'all records.')
    return out


def temperature_invariance(members: dict) -> dict:
    """Does fitting the temperature on the calibration split invalidate anything?

    The third defect was that the ensemble weights were fitted on the
    conformal calibration split. The per-class temperatures are fitted there too,
    which looks like the same defect again -- and it is the same double use of
    one split -- but it cannot move a conformal prediction set. Temperature
    scaling is strictly monotone within a class, so it preserves the ranking of
    calibration scores and applies the same map to the test probabilities; the
    order statistic and the inclusion decisions are unchanged.

    Verified rather than argued: the thresholds move, the sets do not.
    """
    aucs = np.array([macro_auc(y['val'], members[m]['val']) for m in ORDER])
    w = aucs / aucs.sum()
    ens = lambda sp: sum(w[i] * members[m][sp] for i, m in enumerate(ORDER))
    z = {sp: logit(ens(sp)) for sp in ('val', 'cal', 'test')}
    fits = {sp: np.array([fit_temperature(z[sp][:, k], y[sp][:, k]) for k in range(NC)])
            for sp in ('cal', 'val')}

    sets, thr_sets = {}, {}
    for sp, T in fits.items():
        pc = 1.0 / (1.0 + np.exp(-z['cal'] / T))
        pt = 1.0 / (1.0 + np.exp(-z['test'] / T))
        t = C.per_class_thresholds(pc, y['cal'], ALPHA, class_names=SUPER).thresholds
        thr_sets[sp] = t
        sets[sp] = (pt >= t)

    changed = int((sets['cal'] != sets['val']).sum())
    return dict(
        temperature_fitted_on_cal={c: float(fits['cal'][k]) for k, c in enumerate(SUPER)},
        temperature_fitted_on_val={c: float(fits['val'][k]) for k, c in enumerate(SUPER)},
        threshold_fitted_on_cal={c: float(thr_sets['cal'][k]) for k, c in enumerate(SUPER)},
        threshold_fitted_on_val={c: float(thr_sets['val'][k]) for k, c in enumerate(SUPER)},
        n_decisions=int(sets['cal'].size),
        n_decisions_changed=changed,
        conformal_sets_identical=changed == 0,
        _note=('per-class temperature scaling is monotone, so it cannot change a '
               'conformal prediction set or a fixed-threshold decision at 0.5; '
               'it does change ECE, so the double use of the calibration split '
               'still bears on the calibration numbers, not the conformal ones'))


def agreement(mine: dict) -> dict:
    """Diff this run against the independent re-run -- exhaustively.

    analysis/external/bheki_rerun/corrected_results.json is B. Mathunjwa's run
    from the same exported arrays through independently written code. Agreement
    there is the only evidence that the corrected numbers are not an artefact of
    one implementation.

    This walks EVERY scalar in his JSON and requires each one to be either
    compared or explicitly excused. An earlier version compared a hand-picked
    list of 51 quantities and reported max |diff| = 0, while silently never
    looking at `excess` and `full_cov_lab` -- both of which disagreed, because
    the two runs defined them differently. A comparator that chooses what to
    compare will always report agreement on what it chose, so it must not
    choose: anything unmapped is surfaced under `not_compared`.
    """
    src = ROOT / 'analysis' / 'external' / 'bheki_rerun' / 'corrected_results.json'
    if not src.exists():
        return {'status': 'absent', 'expected_at': str(src.relative_to(ROOT))}
    his_all = json.loads(src.read_text())
    runs = [('seed42_submitted', 'A_as_submitted'),
            ('seed42_validrule_calweights', 'B_quantile_fixed'),
            ('seed42_corrected', 'C_fully_corrected')]

    # Paths in his JSON that cannot be compared, each with the reason.
    EXCUSED = {
        'T': 'per-class temperature; monotone, so it cannot move a conformal set '
             '(verified: identical |S| with T fitted on CAL or on VAL)',
        'weights': 'compared via macro_auc; element order is his, not ours',
        'cluster_ci': 'bootstrap interval, not a point estimate; CONSISTENT with '
                      'ours -- at his n_boot=1000 the upper bound varies over '
                      '[0.1166, 0.1193] across seeds and his 0.1189 lies inside '
                      'it (an earlier note here claimed a method difference, '
                      'which came from comparing his 1000-draw interval against '
                      'our 20k-draw one; see clustered_bootstrap.mc_check)',
        'absdiff_slope': 'his own derived diagnostic',
        'exact_slope_ols': 'compared as exact_match_slope/per_record_all',
        'monotone': 'boolean',
    }

    rows, uncompared, worst = [], [], 0.0
    for hkey, mkey in runs:
        if hkey not in his_all or mkey not in mine:
            continue
        h, m = his_all[hkey], mine[mkey]

        # path in his JSON -> value in ours
        want = {'/auc': m['macro_auc_test'],
                '/exact_overall': m['exact_match_overall']}
        for rule in ('global', 'mondrian'):
            r = m[f'set_report_{rule}']
            want[f'/{rule}/midpoint_slope'] = m[f'set_size_{rule}_slope']['midpoint']
            want[f'/{rule}/ols_slope'] = m[f'set_size_{rule}_slope']['per_record_all']
            for b in BAND_NAMES:
                want[f'/{rule}/bands/{b}/size'] = m[f'set_size_{rule}'][b]
                want[f'/{rule}/bands/{b}/n'] = r[b]['n_records']
                want[f'/{rule}/bands/{b}/excess'] = r[b]['net_excess']
                want[f'/{rule}/bands/{b}/full_cov_lab'] = r[b]['full_cov_labelled']
                for c in SUPER:
                    want[f'/{rule}/bands/{b}/cov/{c}'] = r[b]['per_class_coverage'][c]
        for b in BAND_NAMES:
            want[f'/exact/{b}'] = m['exact_match'][b]
            want[f'/ece_uncal/{b}'] = m['ece_uncal'][b]
            want[f'/ece_cal/{b}'] = m['ece_cal'][b]
        want['/exact_slope_ols'] = m['exact_match_slope']['per_record_all']

        for path, hv in _leaves(h):
            top = path.lstrip('/').split('/')[0].split('[')[0]
            if path in want and want[path] is not None:
                d = abs(hv - float(want[path]))
                worst = max(worst, d)
                rows.append(dict(run=hkey, quantity=path, theirs=hv,
                                 mine=float(want[path]), absdiff=d))
            elif top in EXCUSED or path in EXCUSED:
                continue
            else:
                uncompared.append(dict(run=hkey, quantity=path, theirs=hv))

    return dict(status='compared',
                source='analysis/external/bheki_rerun/corrected_results.json',
                n_quantities=len(rows), max_absdiff=worst,
                agree_to_1e_12=bool(worst < 1e-12),
                n_not_compared=len(uncompared),
                not_compared=uncompared,
                excused={k: v for k, v in EXCUSED.items()},
                rows=rows)


# ---------------------------------------------------------------------- main
def band_row(label, d, key):
    return f'  {label:<22s}' + ''.join(f'{d[key][b]:>9.2f}' for b in BAND_NAMES)


def slope_cols(sl: dict) -> str:
    """All three slope conventions side by side; never one standing in for another."""
    return (f'{sl["midpoint"]:>10.4f}{sl["per_record_all"]:>10.4f}'
            f'{sl["per_record_drop_top"]:>10.4f}')


def main() -> None:
    store = {s: load_seed(s) for s in SEEDS}

    print('=' * 86)
    print('CALIBRATION CELL FEASIBILITY  (alpha = 0.10)')
    print('=' * 86)
    print(f'A finite conformal quantile needs n >= {C.min_n_for_finite_quantile(ALPHA)}.\n')
    print(f'  {"band":<8s}{"n":>6s}' + ''.join(f'{c:>8s}' for c in SUPER) + '   degenerate')
    for b in BAND_NAMES:
        npos = y['cal'][bands_cal[b]].sum(0).astype(int)
        bad = [SUPER[k] for k in range(NC)
               if np.ceil((npos[k] + 1) * (1 - ALPHA)) > npos[k]]
        print(f'  {b:<8s}{int(bands_cal[b].sum()):>6d}' +
              ''.join(f'{n:>8d}' for n in npos) +
              ('   ' + ', '.join(bad) if bad else '   --'))
    gpos = y['cal'].sum(0).astype(int)
    print(f'  {"GLOBAL":<8s}{len(y["cal"]):>6d}' + ''.join(f'{n:>8d}' for n in gpos) +
          '   --   <- global never clips, min n = ' + str(int(gpos.min())))

    results = {}
    for tag, wsplit, corr in [('A_as_submitted', 'cal', False),
                              ('B_quantile_fixed', 'cal', True),
                              ('C_fully_corrected', 'val', True)]:
        results[tag] = run_variant(store[42], wsplit, corr)

    print('\n' + '=' * 86)
    print('SEED 42 -- WHAT EACH FIX CHANGES')
    print('=' * 86)
    print(f'  {"":<22s}' + ''.join(f'{b:>9s}' for b in BAND_NAMES) +
          f'{"mid":>10s}{"rec-all":>10s}{"rec-drop":>10s}   <- slope/decade')
    for tag, d in results.items():
        print(f'\n{tag}   weights on {d["weight_split"].upper()}, '
              f'quantile {"valid" if d["corrected"] else "CLIPPED"}, '
              f'macro-AUC {d["macro_auc_test"]:.4f}')
        print(band_row('mondrian |S|', d, 'set_size_mondrian') + slope_cols(d['set_size_mondrian_slope']))
        print(band_row('global |S|', d, 'set_size_global') + slope_cols(d['set_size_global_slope']))
        print(band_row('exact-match @0.5', d, 'exact_match') + slope_cols(d['exact_match_slope'])
              + f'   rho {d["exact_match_rho"]:+.4f}')
        deg = {b: v for b, v in d['mondrian_degenerate'].items() if v}
        if deg:
            print(f'  {"degenerate cells":<22s} ' +
                  '; '.join(f'{b}: {", ".join(v)}' for b, v in deg.items()))

    a, c = results['A_as_submitted'], results['C_fully_corrected']
    print('\n' + '=' * 86)
    print('HEADLINE')
    print('=' * 86)
    print(f'  Mondrian, as submitted : {a["set_size_mondrian"]["<40"]:.2f} (<40) -> '
          f'{a["set_size_mondrian"]["80+"]:.2f} (80+)   '
          f'{100 * (a["set_size_mondrian"]["80+"] / a["set_size_mondrian"]["<40"] - 1):+.0f}%')
    print(f'  Mondrian, corrected    : {c["set_size_mondrian"]["<40"]:.2f} (<40) -> '
          f'{c["set_size_mondrian"]["80+"]:.2f} (80+)   '
          f'{100 * (c["set_size_mondrian"]["80+"] / c["set_size_mondrian"]["<40"] - 1):+.0f}%')
    print(f'  Global,   as submitted : {a["set_size_global"]["<40"]:.2f} -> '
          f'{a["set_size_global"]["80+"]:.2f}')
    print(f'  Global,   corrected    : {c["set_size_global"]["<40"]:.2f} -> '
          f'{c["set_size_global"]["80+"]:.2f}   <- the surviving claim')
    print('    (the global numbers DID move, 1.32->1.30 and 2.73->2.68, because the')
    print('     off-by-one touched every cell. What is unaffected is the DIRECTION and')
    print('     rough magnitude -- the degenerate-cell defect is Mondrian-only.)')
    print(f'\n  weights  CAL-fitted {list(a["weights"].values())}')
    print(f'           VAL-fitted {list(c["weights"].values())}')

    print('\n' + '=' * 86)
    print('ALL FOUR SEEDS, FULLY CORRECTED')
    print('=' * 86)
    multiseed = {}
    print(f'  {"seed":<6s}{"run":<8s}' + ''.join(f'{b:>9s}' for b in BAND_NAMES) +
          f'{"mond.slope":>13s}{"glob.slope":>12s}   (per-record, top-coded dropped)')
    for s in SEEDS:
        for run, mem in (('NB14', store[s]), ('NB13', nb13_members(s, store))):
            if s == 42 and run == 'NB13':
                continue
            r = run_variant(mem, 'val', True)
            multiseed[f'seed{s}_{run}'] = r
            print(f'  {s:<6d}{run:<8s}' +
                  ''.join(f'{r["set_size_mondrian"][b]:>9.2f}' for b in BAND_NAMES) +
                  f'{r["set_size_mondrian_slope"]["per_record_drop_top"]:>13.4f}'
                  f'{r["set_size_global_slope"]["per_record_drop_top"]:>12.4f}')

    print('\n' + '=' * 86)
    print("ISOLATING THE <40 SMALL-CELL RULE  (ensemble fixed, correct rank elsewhere)")
    print('=' * 86)
    sct = small_cell_table(store[42])
    print(f'  {"<40 handling":<22s}' + ''.join(f'{b:>9s}' for b in BAND_NAMES) + '   80+ vs <40')
    for mode, label in (('clip', 'clip (as submitted)'), ('global', 'global fallback'),
                        ('valid', 'valid (+inf)')):
        r = sct[mode]
        print(f'  {label:<22s}' + ''.join(f'{r["set_size"][b]:>9.2f}' for b in BAND_NAMES) +
              f'{r["pct_80plus_vs_under40"]:>+12.0f}%')
    print('  -> clip and global fallback agree; only the valid rule reverses the sign.')

    print('\n' + '=' * 86)
    print('DID THE 300-RESAMPLE STABILITY CHECK CLIP?  (analysis/11:450)')
    print('=' * 86)
    rcr = resample_clip_rates()
    for c, v in rcr['degenerate_rate'].items():
        print(f'  <40 {c:<5s} degenerate in {100 * v:5.1f}% of resamples')
    print(f'  at least one of the three : {100 * rcr["at_least_one_degenerate"]:5.1f}%')
    print(f'  all three                 : {100 * rcr["all_three_degenerate"]:5.1f}%')
    print('  -> NOT every resample. The check is unusable because it reused the')
    print('     defective quantile, not because every draw hit the clip.')

    print('\n' + '=' * 86)
    print('PATIENT-CLUSTERED BOOTSTRAP, FULLY CORRECTED  (95% percentile CI)')
    print('=' * 86)
    boot = {}
    vec = results['C_fully_corrected']['vectors']
    for name, v in (('global |S|', vec['global_']),
                    ('mondrian |S|', vec['mondrian']),
                    ('exact-match @0.5', vec['exact'])):
        sl = slopes(v, bootstrap=True)
        boot[name] = sl
        for conv in ('per_record_all', 'per_record_drop_top'):
            b = sl[f'{conv}_boot']
            print(f'  {name:<18s}{conv:<22s}{sl[conv]:>9.4f}  '
                  f'[{b["ci95"][0]:+.4f}, {b["ci95"][1]:+.4f}]  '
                  f'n={b["n_records"]} records / {b["n_patients"]} patients')
    print(f'  ({boot["global |S|"]["per_record_all_boot"]["n_patients_multi"]} patients '
          f'contribute more than one TEST record, so records are not independent.)')
    mc = boot['global |S|']['mc_check']
    print(f'  interval\'s own MC spread at n_boot={mc["n_boot"]} over {mc["n_seeds"]} seeds: '
          f'lower [{mc["lower_range"][0]:.4f}, {mc["lower_range"][1]:.4f}], '
          f'upper [{mc["upper_range"][0]:.4f}, {mc["upper_range"][1]:.4f}]')
    print('  -> the re-run\'s [0.0834, 0.1189] lies inside that; the two bootstraps agree.')

    print('\n' + '=' * 86)
    print('BAND MEANS WITH PATIENT-CLUSTERED INTERVALS, FULLY CORRECTED')
    print('=' * 86)
    bci = band_mean_cis(vec)
    for name in ('global |S|', 'mondrian |S|', 'exact-match @0.5'):
        print(f'  {name:<18s}' + ''.join(
            f'{bci[name][b]["mean"]:>7.3f} [{bci[name][b]["ci95"][0]:.2f},'
            f'{bci[name][b]["ci95"][1]:.2f}]' for b in BAND_NAMES))

    print('\n' + '=' * 86)
    print('WHICH RULE IS "EXACT-MATCH"?  (Table II column vs. its footnote)')
    print('=' * 86)
    emr = exact_match_rules(store[42])
    for key, lbl in (('fixed_half_calibrated', 'fixed 0.5, calibrated'),
                     ('fixed_half_uncalibrated', 'fixed 0.5, uncalibrated'),
                     ('validation_tuned', 'VALIDATION-tuned per class'),
                     ('footnote_as_published', 'footnote as published')):
        print(f'  {lbl:<28s}' + ''.join(f'{100 * emr[key][b]:>8.1f}%' for b in BAND_NAMES))
    print(f'  the two fixed-0.5 rows differ by at most '
          f'{emr["max_absdiff_half_cal_vs_raw"]:.0e} per record: temperature scaling')
    print('  fixes p=0.5, so "pre-calibration at 0.5" is the same number, not a lower one.')

    print('\n' + '=' * 86)
    print('SECOND PROBABILITY BASIS  (raw uncalibrated InceptionTime1D)')
    print('=' * 86)
    sb = second_basis(store[42])
    print(f'  infeasible cells: ' + '; '.join(
        f'{b}: {", ".join(v) if v else "--"}' for b, v in sb['infeasible_cells'].items()))
    for policy in ('global', 'global_fallback', 'infeasible'):
        r = sb[policy]
        print(f'  {policy:<16s}' + ''.join(f'{r["by_band"][b]["set_size"]:>9.2f}'
                                           for b in BAND_NAMES) +
              f'   slope {r["slope"]["per_record_drop_top"]:+.4f}/decade')
        print(f'  {"":16s}' + ''.join(f'{100 * r["by_band"][b]["label_coverage"]:>8.1f}%'
                                      for b in BAND_NAMES) + '   label-level coverage')
    print('  -> the same three <40 cells are infeasible on this basis too, so the')
    print('     per-band replication tested the fallback policy, not the youngest band.')
    print('     `global` (one threshold per class on the whole split) is the replication')
    print('     of the surviving claim: rho %+.3f.' % sb['global']['spearman_rho'])

    print('\n' + '=' * 86)
    print('AGREEMENT WITH THE INDEPENDENT RE-RUN')
    print('=' * 86)
    agr = agreement(results)
    if agr['status'] != 'compared':
        print(f'  corrected_results.json not found at {agr["expected_at"]}')
    else:
        print(f'  {agr["n_quantities"]} quantities compared, max |diff| = {agr["max_absdiff"]:.3e}')
        for r in sorted(agr['rows'], key=lambda r: -r['absdiff'])[:5]:
            print(f'    {r["run"]:<30s}{r["quantity"]:<34s}'
                  f'{r["theirs"]:>12.6f}{r["mine"]:>12.6f}{r["absdiff"]:>12.2e}')
        if agr['n_not_compared']:
            print(f'  !! {agr["n_not_compared"]} scalars in his JSON were NOT compared '
                  'and are not excused:')
            for r in agr['not_compared'][:12]:
                print(f'    {r["run"]:<30s}{r["quantity"]:<34s}{r["theirs"]:>12.6f}')
        else:
            print('  every scalar in his JSON is either compared or excused with a reason')

    print('\n' + '=' * 86)
    print('DECOMPOSING THE SURVIVING GLOBAL GRADIENT')
    print('=' * 86)
    dec = decompose_gradient(store[42])
    print(f'  {"term":<24s}' + ''.join(f'{b:>9s}' for b in BAND_NAMES)
          + f'{"drop-top":>12s}{"all":>9s}{"midpoint":>10s}')
    for k, lbl in (('set_size', 'mean |S|'), ('n_labels', 'mean |Y| (comorbidity)'),
                   ('false_positives', 'mean |S\\Y| (the model)'),
                   ('missed', 'mean |Y\\S| (missed)')):
        d = dec[k]
        print(f'  {lbl:<24s}' + ''.join(f'{d["by_band"][b]:>9.3f}' for b in BAND_NAMES)
              + f'{d["slope"]["per_record_drop_top"]:>12.4f}'
              f'{d["slope"]["per_record_all"]:>9.4f}{d["slope"]["midpoint"]:>10.4f}')
    print(f'  slopes per decade; the paper quotes drop-top (n='
          f'{dec["set_size"]["slope"]["per_record_drop_top_n"]}). identity |S|=|Y|+|S\\Y|-|Y\\S| '
          f'holds to {dec["slope_identity_check"]["max_absdiff"]:.1e}')
    print(f'  -> {100 * dec["comorbidity_share_of_gradient"]:.0f}% of the |S| gradient is '
          'older patients carrying more diagnoses,')
    print('     not the model being less certain. State the claim on |S\\Y|.')
    print(f'     comorbidity share by convention: '
          + ', '.join(f'{k.replace("per_record_", "")} {100 * v:.0f}%'
                      for k, v in dec['comorbidity_share_sensitivity'].items()))

    print('\n' + '=' * 86)
    print('PER-CLASS COVERAGE -- WHAT ONE GLOBAL THRESHOLD ACTUALLY BUYS')
    print('=' * 86)
    cov = coverage_audit(results['C_fully_corrected'])
    tgt = cov['target']
    print(f'  Split conformal guarantees MARGINAL coverage at {tgt:.0%}, pooled over')
    print('  classes and records. It does not promise it class by class or band by band.')
    for rule in ('global', 'mondrian'):
        print(f'\n  pooled, {rule} threshold   (per-class sensitivity, patient-clustered CI)')
        print(f'    {"class":<7s}{"cover":>8s}{"n+":>6s}{"95% CI":>18s}'
              f'{"z(clust)":>10s}{"z(binom)":>10s}')
        for c in SUPER:
            r = cov['pooled'][rule][c]
            lo, hi = r['ci95']
            flag = '' if r['covers_target'] else ('  <- BELOW' if hi < tgt else '')
            print(f'    {c:<7s}{r["coverage"]:>8.3f}{r["n_test_pos"]:>6d}'
                  f'   [{lo:.3f}, {hi:.3f}]{r["z_clustered"]:>10.2f}'
                  f'{r["z_binomial"]:>10.2f}{flag}')
    for rule in ('global', 'mondrian'):
        print(f'\n  by band, {rule} threshold   (cell = coverage / n test positives)')
        print(f'    {"band":<8s}' + ''.join(f'{c:>16s}' for c in SUPER))
        for b in BAND_NAMES:
            cells = []
            for c in SUPER:
                r = cov['by_band'][rule][b][c]
                if r['coverage'] is None:
                    cells.append(f'{"-":>16s}')
                else:
                    mark = '*' if r['coverage'] < tgt else ' '
                    cells.append(f'{r["coverage"]:>10.3f}/{r["n_test_pos"]:<4d}{mark}'[:16].rjust(16))
            print(f'    {b:<8s}' + ''.join(cells))
    print(f'\n  * = below {tgt:.0%}. No multiplicity correction across 5 classes x 4 bands.')
    worst = sorted([r for r in cov['below_target'] if r['scope'] == 'band'],
                   key=lambda r: r['coverage'])[:5]
    print('  worst cells: ' + '; '.join(
        f'{r["rule"]} {r["band"]} {r["cls"]} {r["coverage"]:.3f} (n={r["n"]})' for r in worst))

    print('\n' + '=' * 86)
    print('ARE CALIBRATION AND TEST EXCHANGEABLE, CLASS BY CLASS?')
    print('=' * 86)
    print('  Validity assumes it. If the score distributions differ, the quantile is')
    print('  fitted to one distribution and applied to another, and coverage can miss')
    print('  the target with no coding defect left to blame.')
    print(f'  {"class":<7s}{"n+ cal":>8s}{"n+ test":>9s}{"mean s cal":>12s}'
          f'{"mean s test":>13s}{"KS":>8s}{"p":>10s}{"age cal":>9s}{"age test":>10s}'
          f'{"sc+":>5s}{"st+":>5s}')
    print('  (age means exclude the age=300 sentinel; sc+/st+ count the sentinels dropped)')
    for c in SUPER:
        e = cov['exchangeability'][c]
        print(f'  {c:<7s}{e["n_cal_pos"]:>8d}{e["n_test_pos"]:>9d}'
              f'{e["mean_score_cal"]:>12.4f}{e["mean_score_test"]:>13.4f}'
              f'{e["ks_statistic"]:>8.3f}{e["ks_pvalue"]:>10.4f}'
              f'{e["mean_age_cal_pos_excl_topcode"]:>9.1f}'
              f'{e["mean_age_test_pos_excl_topcode"]:>10.1f}'
              f'{e["n_topcoded_cal_pos"]:>5d}{e["n_topcoded_test_pos"]:>5d}')

    print('\n' + '=' * 86)
    print('TABLE VIII, RECOMPUTED ON THE CORRECTED RUN')
    print('=' * 86)
    tt = trend_tests(results['C_fully_corrected'])
    print(f'  covariates: {tt["covariates"]}')
    print(f'  {"outcome":<22s}' + ''.join(f'{b:>9s}' for b in BAND_NAMES)
          + f'{"KW H":>9s}{"rho":>8s}{"slope":>10s}{"p":>11s}{"adj":>10s}')
    for label, r in tt['outcomes'].items():
        d = r['drop_top']
        adj = (f'{d["beta_adjusted_signal_quality"]:>10.4f}'
               if 'beta_adjusted_signal_quality' in d else f'{"n/a":>10s}')
        print(f'  {label:<22s}' + ''.join(f'{r["band_means"][b]:>9.3f}' for b in BAND_NAMES)
              + f'{r["kruskal_h"]:>9.1f}{r["spearman_rho"]:>+8.3f}'
              f'{d["beta"]:>+10.4f}{d["p"]:>11.1e}' + adj)
    print('  slopes per decade, top-coded dropped (n='
          f'{tt["outcomes"]["global set size"]["drop_top"]["n"]}); adj = adjusted for'
          ' the four signal-quality covariates')
    mr = tt['outcomes']['mondrian set size']
    print(f'  -> mondrian slope is {mr["drop_top"]["beta"]:+.4f}/decade: the sign reverses.'
          ' Not quotable as a')
    print('     trend (three infeasible under-40 cells); cited only for the reversal.')

    print('\n' + '=' * 86)
    print('WHERE THE TOP-CODED RECORDS SIT')
    print('=' * 86)
    tc = topcode_census()
    for split in ('cal', 'test'):
        print(f'  {split.upper():<6s}' + ''.join(f'{b:>14s}' for b in BAND_NAMES))
        print(f'  {"n":<6s}' + ''.join(f'{tc[split][b]["n"]:>14d}' for b in BAND_NAMES))
        print(f'  {"top-coded":<6s}'
              + ''.join(f'{tc[split][b]["n_topcoded"]:>9d} ({tc[split][b]["pct_of_band"]:>3.0f}%)'
                        for b in BAND_NAMES))

    print('\n' + '=' * 86)
    print('IS THE TEMPERATURE A FOURTH INSTANCE OF DEFECT 3?')
    print('=' * 86)
    ti = temperature_invariance(store[42])
    print(f'  T on CAL   {[round(v, 4) for v in ti["temperature_fitted_on_cal"].values()]}')
    print(f'  T on VAL   {[round(v, 4) for v in ti["temperature_fitted_on_val"].values()]}')
    print(f'  thresholds move: CAL {[round(v, 4) for v in ti["threshold_fitted_on_cal"].values()]}')
    print(f'                   VAL {[round(v, 4) for v in ti["threshold_fitted_on_val"].values()]}')
    print(f'  conformal decisions changed: {ti["n_decisions_changed"]} of {ti["n_decisions"]}')
    print('  -> monotone, so NOT a defect for the conformal sets. What remains is that')
    print('     CAL carries the weights, the temperatures and the quantiles at once; every')
    print('     reported number is still evaluated on the disjoint TEST fold.')

    payload = dict(
        meta=dict(alpha=ALPHA, min_n_for_finite_quantile=C.min_n_for_finite_quantile(ALPHA),
                  exact_match_rule='fixed 0.5 everywhere',
                  source='outputs/cached_probabilities/ (see PROVENANCE.json there)'),
        seed42_variants=results, multiseed_corrected=multiseed,
        small_cell_rule_isolated=sct, resample_clip_rates=rcr,
        clustered_bootstrap={k: v for k, v in boot.items()},
        band_mean_cis=bci, second_basis=sb, exact_match_rules=emr,
        gradient_decomposition=dec, coverage_audit=cov, trend_tests=tt,
        topcode_census=tc, temperature_invariance=ti,
        agreement_with_independent_rerun=agr)
    for d in list(results.values()) + list(multiseed.values()):
        d.pop('vectors', None)
    out = OUT_VAL / '15_corrected_pipeline.json'
    out.write_text(json.dumps(payload, indent=2))
    print(f'\nwrote {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
