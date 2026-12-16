"""Every ensemble-dependent number upstream of the conformal stage, on VALIDATION weights.

Why this script exists
----------------------
The desk reject's second point was that the ensemble weights were fitted on the
CONFORMAL_CALIBRATION split, the same split that fits the temperatures and the
conformal quantiles. `analysis/15_corrected_pipeline.py` moved the weights to
VALIDATION (variant C) for everything it computes -- conformal sets, coverage,
the gradient decomposition, Table V, the reseeded runs. The numbers that sit
upstream of it were never recomputed: Table I (discrimination, NB07), Table II's
per-band macro-AUC, Table III (ECE by band and the per-band temperature test),
the Section V-B calibration and error-detection figures, and Fig. 2. They were
still on the CAL-fitted weights 0.3273/0.3372/0.3355.

What it does
------------
For each weighting -- `cal` (as submitted) and `val` (corrected) -- it rebuilds
the ensemble from the cached member probabilities and recomputes those numbers
with the procedure that originally produced them, random-number stream included:

    table_I          NB07 cells 10-17: record bootstrap, rng(42), shared indices
    cluster_auc      Revision_M1_M2 cell 15: patient-cluster bootstrap, rng(42)
    table_II_auc     per-band macro-AUC, one rng(42) shared across the bands
    table_III        per-band temperature test, one rng(42) shared across bands
    section_VB       overall macro-ECE and error-detection AUCs, rng(42)
    ece_band_slope   analysis/11: patient-clustered within-band, rng(42)

The `cal` run is a receipt: it must reproduce, to the printed digit, the values
the manuscript published, or the procedure is not the one that produced them and
the `val` numbers would differ for a reason other than the weights. The script
exits non-zero if any receipt fails. Only then is the `val` run trusted.

    .venv/bin/python -I analysis/16_upstream_validation_weights.py

Runs from outputs/cached_probabilities/ in about six minutes on a CPU
(measured 2026-12-16).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent / 'lib'))
import calibration as CAL  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / 'outputs' / 'cached_probabilities'
OUT_VAL = ROOT / 'outputs' / 'dataset_validation'
OUT_JSON = OUT_VAL / '16_upstream_validation_weights.json'
# Fig. 2 is drawn from these arrays (gitignored, regenerated here); the figure script
# asserts every drawn number against OUT_JSON, so the pair cannot drift apart.
OUT_FIG_ARRAYS = OUT_VAL / '16_fig2_inputs.npz'

SUPER = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
ORDER = ['DualBranchECGNet', 'InceptionTime1D', 'ResNet1D101']
ANCHOR = 'InceptionTime1D'
NC, EPS = 5, 1e-6
BAND_NAMES = ['<40', '40-65', '65-80', '80+']
BAND_MID = np.array([32.5, 52.5, 72.5, 85.0])
SEED = 42           # every original procedure seeded its bootstrap with 42
N_BOOT = 1000
TAU_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)   # NB07's Fmax sweep
CI = (2.5, 97.5)

# What the manuscript printed under CAL weights (Tables I-III, Section V-B).
# Table I has no archived JSON -- NB07 only printed it -- so its values are
# recorded here. The others are read from the archived JSON they came from.
PUBLISHED_TABLE_I = {
    'single': {'macro_auc': (0.9226, [0.9158, 0.9294]), 'fmax': (0.7402, [0.7261, 0.7553]),
               'macro_auprc': (0.8083, [0.7931, 0.8250])},
    'ensemble': {'macro_auc': (0.9245, [0.9176, 0.9315]), 'fmax': (0.7467, [0.7331, 0.7625]),
                 'macro_auprc': (0.8150, [0.7987, 0.8312])},
    'delta': {'macro_auc': (0.0018, [-0.0010, 0.0045]), 'fmax': (0.0068, [-0.0017, 0.0147]),
              'macro_auprc': (0.0066, [0.0002, 0.0131])},
    'per_class': {'NORM': (0.9483, [0.9401, 0.9562]), 'MI': (0.9209, [0.9086, 0.9336]),
                  'STTC': (0.9361, [0.9247, 0.9460]), 'CD': (0.9148, [0.8996, 0.9287]),
                  'HYP': (0.9023, [0.8812, 0.9232])},
}
PUBLISHED_CLUSTER_AUC = [0.9174, 0.9318]


# ----------------------------------------------------------------------- data
ix = np.load(CACHE / 'split_index.npz')
y = {k: ix[f'y_{k}'].astype(np.float64) for k in ('val', 'cal', 'test')}
age = {k: ix[f'age_{k}'].astype(np.float64) for k in ('val', 'cal', 'test')}
pid_test = ix['patient_id_test']
_m = np.load(CACHE / 'probs_seed42.npz')
members = {m: {k: _m[f'p_{k}_{m}'] for k in ('val', 'cal', 'test')} for m in ORDER}


def bands(a: np.ndarray) -> list[np.ndarray]:
    return [a < 40, (a >= 40) & (a < 65), (a >= 65) & (a < 80), a >= 80]


bands_cal, bands_test = bands(age['cal']), bands(age['test'])


# ------------------------------------------------------------------- metrics
def macro_auc(Y, P) -> float:
    return float(np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in range(Y.shape[1])]))


def macro_auprc(Y, P) -> float:
    return float(np.mean([average_precision_score(Y[:, k], P[:, k]) for k in range(Y.shape[1])]))


def fmax(Y, P) -> float:
    """NB07's Fmax: best macro-F1 over one global threshold on TAU_GRID.

    Vectorised. Identical to NB07's per-class `f1_score(..., zero_division=0)`
    loop, because F1 = 2TP / (2TP + FP + FN) and is 0 exactly when that
    denominator is 0 or TP is 0 -- which is what zero_division=0 returns. The
    receipt below checks this against the published value rather than assuming it.
    """
    Yb = Y.astype(bool)
    best = -1.0
    for t in TAU_GRID:
        pred = P >= t
        tp = (pred & Yb).sum(0)
        fp = (pred & ~Yb).sum(0)
        fn = (~pred & Yb).sum(0)
        den = 2 * tp + fp + fn
        f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
        best = max(best, float(f1.mean()))
    return best


def headline_metrics(Y, P) -> dict:
    return {'macro_auc': macro_auc(Y, P), 'fmax': fmax(Y, P), 'macro_auprc': macro_auprc(Y, P)}


def logit(p):
    return np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS))


def fit_temperature(z, yk) -> float:
    def nll(T):
        p = np.clip(1.0 / (1.0 + np.exp(-z / T)), 1e-7, 1 - 1e-7)
        return -np.mean(yk * np.log(p) + (1 - yk) * np.log(1 - p))

    return float(minimize_scalar(nll, bounds=(0.25, 5.0), method='bounded').x)


def temperatures(p_cal, y_cal) -> np.ndarray:
    z = logit(p_cal)
    return np.array([fit_temperature(z[:, k], y_cal[:, k]) for k in range(NC)])


def apply_t(p, T):
    return 1.0 / (1.0 + np.exp(-logit(p) / T))


def mece(Y, P) -> float:
    return CAL.macro_ece(Y, P).value


def entropy(p):
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return (-(q * np.log(q) + (1 - q) * np.log(1 - q))).mean(1)


def pct(v) -> list[float]:
    return [float(x) for x in np.percentile(v, CI)]


def all_labels_present(Y) -> bool:
    s = Y.sum(0)
    return bool(((s > 0) & (s < len(Y))).all())


# -------------------------------------------------------------- the ensemble
def build(weight_split: str) -> dict:
    aucs = np.array([macro_auc(y[weight_split], members[m][weight_split]) for m in ORDER])
    w = aucs / aucs.sum()
    ens = {k: sum(w[i] * members[m][k] for i, m in enumerate(ORDER)) for k in ('cal', 'test')}
    T = temperatures(ens['cal'], y['cal'])
    return dict(w=w, p_cal=ens['cal'], p_test=ens['test'], T=T,
                p_test_c=apply_t(ens['test'], T), p_cal_c=apply_t(ens['cal'], T))


# ------------------------------------------------------------------ Table I
def table_I(e: dict) -> dict:
    """NB07 cells 10, 12, 15, 17, in order, on one rng stream."""
    Y, Ps, Pe = y['test'], members[ANCHOR]['test'], e['p_test']
    N = len(Y)
    point = {'single': headline_metrics(Y, Ps), 'ensemble': headline_metrics(Y, Pe)}
    rng = np.random.default_rng(SEED)
    keys = list(point['single'])
    boot = {t: {k: np.empty(N_BOOT) for k in keys} for t in ('single', 'ensemble')}
    for b in range(N_BOOT):
        idx = rng.integers(0, N, size=N)
        for t, P in (('single', Ps), ('ensemble', Pe)):
            r = headline_metrics(Y[idx], P[idx])
            for k in keys:
                boot[t][k][b] = r[k]
    pc = np.empty((N_BOOT, NC))
    for b in range(N_BOOT):
        idx = rng.integers(0, N, size=N)
        for k in range(NC):
            pc[b, k] = roc_auc_score(Y[idx, k], Pe[idx, k])
    out = {t: {k: dict(point=point[t][k], ci95=pct(boot[t][k])) for k in keys}
           for t in ('single', 'ensemble')}
    out['delta'] = {k: dict(mean=float(np.mean(boot['ensemble'][k] - boot['single'][k])),
                            ci95=pct(boot['ensemble'][k] - boot['single'][k])) for k in keys}
    out['per_class'] = {c: dict(point=float(roc_auc_score(Y[:, k], Pe[:, k])), ci95=pct(pc[:, k]))
                        for k, c in enumerate(SUPER)}
    return out


def cluster_auc(e: dict) -> dict:
    """Revision_M1_M2 cell 15: patient-cluster bootstrap of the ensemble macro-AUC.

    Only the ensemble AUC is computed; the original also scored the anchor and
    Fmax/AUPRC on each draw, which consumes no random numbers, so the stream and
    the interval are unchanged by the omission. A draw is redrawn when a class
    lacks positives or negatives, exactly as the original's ValueError retry.
    """
    uniq = np.unique(pid_test)
    by_pid = {p: np.flatnonzero(pid_test == p) for p in uniq}
    rng = np.random.default_rng(SEED)
    v = np.empty(N_BOOT)
    for b in range(N_BOOT):
        while True:
            idx = np.concatenate([by_pid[p] for p in rng.choice(uniq, size=len(uniq), replace=True)])
            if all_labels_present(y['test'][idx]):
                break
        v[b] = macro_auc(y['test'][idx], e['p_test'][idx])
    return dict(point=macro_auc(y['test'], e['p_test']), ci95=pct(v),
                n_patients=int(len(uniq)), n_records=int(len(pid_test)))


# ----------------------------------------------------------------- Table II
def table_II_auc(e: dict) -> dict:
    rng = np.random.default_rng(SEED)
    out = {}
    for b, m in zip(BAND_NAMES, bands_test):
        rows = np.flatnonzero(m)
        Y, P = y['test'][rows], e['p_test'][rows]
        v = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(rows), len(rows))
            if all_labels_present(Y[i]):
                v.append(macro_auc(Y[i], P[i]))
        out[b] = dict(n=int(len(rows)), point=macro_auc(Y, P), ci95=pct(v), n_valid_boot=len(v))
    return out


# ---------------------------------------------------------------- Table III
def table_III(e: dict) -> dict:
    """ECE by band: uncalibrated, global T, per-band T, and the per-band test."""
    rng = np.random.default_rng(SEED)
    out = {}
    for b, mc, mt in zip(BAND_NAMES, bands_cal, bands_test):
        Tb = temperatures(e['p_cal'][mc], y['cal'][mc])
        rows = np.flatnonzero(mt)
        Y = y['test'][rows]
        U, G = e['p_test'][rows], e['p_test_c'][rows]
        Pb = apply_t(e['p_test'][rows], Tb)
        v = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(rows), len(rows))
            v.append((mece(Y[i], U[i]), mece(Y[i], G[i]), mece(Y[i], Pb[i])))
        v = np.array(v)
        out[b] = dict(n_test=int(len(rows)), n_cal=int(mc.sum()),
                      T_per_band=dict(zip(SUPER, map(float, Tb))),
                      ece_uncal=mece(Y, U), ece_global_temp=mece(Y, G), ece_per_band_temp=mece(Y, Pb),
                      ece_uncal_ci=pct(v[:, 0]), ece_global_temp_ci=pct(v[:, 1]),
                      ece_per_band_temp_ci=pct(v[:, 2]),
                      delta_perband_minus_global=mece(Y, Pb) - mece(Y, G),
                      delta_ci=pct(v[:, 2] - v[:, 1]))
    return out


# --------------------------------------------------------------- Section V-B
def section_VB(e: dict) -> dict:
    Y, U, Pc = y['test'], e['p_test'], e['p_test_c']
    disagreement = np.stack([members[m]['test'] for m in ORDER]).std(0).mean(1)
    ent = entropy(Pc)
    wrong = ~((Pc >= 0.5) == Y).all(1)
    rng = np.random.default_rng(SEED)
    N = len(Y)
    v = []
    for _ in range(N_BOOT):
        i = rng.integers(0, N, N)
        v.append((mece(Y[i], U[i]), mece(Y[i], Pc[i]),
                  roc_auc_score(wrong[i], disagreement[i]), roc_auc_score(wrong[i], ent[i])))
    v = np.array(v)
    per_class = lambda P: [CAL.ece(Y[:, k], P[:, k]) for k in range(NC)]  # noqa: E731
    return dict(
        macro_ece_uncal=dict(point=mece(Y, U), ci95=pct(v[:, 0])),
        macro_ece_cal=dict(point=mece(Y, Pc), ci95=pct(v[:, 1])),
        per_class_ece_uncal=dict(zip(SUPER, per_class(U))),
        per_class_ece_cal=dict(zip(SUPER, per_class(Pc))),
        errdet_auc_disagreement=dict(point=float(roc_auc_score(wrong, disagreement)), ci95=pct(v[:, 2])),
        errdet_auc_entropy=dict(point=float(roc_auc_score(wrong, ent)), ci95=pct(v[:, 3])),
        decision_changes_at_half=int(((U >= 0.5) != (Pc >= 0.5)).sum()),
        n_decisions=int(U.size))


def ece_band_slope(e: dict) -> dict:
    """analysis/11's band-level ECE slope, patient-clustered within band."""
    groups = []
    for m in bands_test:
        rows = np.flatnonzero(m)
        uniq, inv = np.unique(pid_test[rows], return_inverse=True)
        groups.append((rows, uniq, [np.flatnonzero(inv == j) for j in range(len(uniq))]))
    rng = np.random.default_rng(SEED)
    Y, P = y['test'], e['p_test_c']
    point = [mece(Y[m], P[m]) for m in bands_test]
    sl = []
    for _ in range(N_BOOT):
        eb = []
        for rows, uniq, g in groups:
            pick = rng.integers(0, len(uniq), len(uniq))
            s = rows[np.concatenate([g[j] for j in pick])]
            eb.append(mece(Y[s], P[s]))
        sl.append(np.polyfit(BAND_MID, eb, 1)[0])
    sl = np.array(sl) * 10
    return dict(by_band=dict(zip(BAND_NAMES, point)),
                slope_per_decade=float(np.polyfit(BAND_MID, point, 1)[0] * 10),
                ci95=pct(sl), share_positive=float((sl > 0).mean()), n_boot=N_BOOT,
                estimator='band means vs band midpoints, patient-clustered within band')


def run(weight_split: str) -> dict:
    e = build(weight_split)
    Y = y['test']
    equal = sum(members[m]['test'] for m in ORDER) / 3.0
    return dict(
        weight_split=weight_split,
        weights=dict(zip(ORDER, map(float, e['w']))),
        temperature=dict(zip(SUPER, map(float, e['T']))),
        equal_weight_macro_auc=macro_auc(Y, equal),
        table_I=table_I(e), cluster_auc=cluster_auc(e), table_II_auc=table_II_auc(e),
        table_III=table_III(e), section_VB=section_VB(e), ece_band_slope=ece_band_slope(e),
        _arrays=e)


# ------------------------------------------------------------------ receipts
def receipts(r: dict) -> list[tuple[str, float, float, bool]]:
    """The CAL run must reproduce every published value to its printed digit."""
    rows = []

    def same(label, mine, published, dp=4):
        """Printed values (dp=4) must match to the printed digit. Archived JSON
        values (dp=6) must match to 1e-7: the cached arrays are float32 values
        widened to float64, which moves ECE by ~1e-9 -- enough to straddle a
        6th-decimal rounding boundary, far too little to be a different procedure."""
        ok = (round(mine, dp) == round(published, dp)) if dp == 4 else abs(mine - published) < 1e-7
        rows.append((label, mine, published, ok))

    t1 = r['table_I']
    for grp in ('single', 'ensemble'):
        for k, (pt, ci) in PUBLISHED_TABLE_I[grp].items():
            same(f'T1 {grp} {k}', t1[grp][k]['point'], pt)
            same(f'T1 {grp} {k} lo', t1[grp][k]['ci95'][0], ci[0])
            same(f'T1 {grp} {k} hi', t1[grp][k]['ci95'][1], ci[1])
    for k, (m, ci) in PUBLISHED_TABLE_I['delta'].items():
        same(f'T1 delta {k}', t1['delta'][k]['mean'], m)
        same(f'T1 delta {k} lo', t1['delta'][k]['ci95'][0], ci[0])
        same(f'T1 delta {k} hi', t1['delta'][k]['ci95'][1], ci[1])
    for c, (pt, ci) in PUBLISHED_TABLE_I['per_class'].items():
        same(f'T1 {c}', t1['per_class'][c]['point'], pt)
        same(f'T1 {c} lo', t1['per_class'][c]['ci95'][0], ci[0])
        same(f'T1 {c} hi', t1['per_class'][c]['ci95'][1], ci[1])
    same('cluster AUC lo', r['cluster_auc']['ci95'][0], PUBLISHED_CLUSTER_AUC[0])
    same('cluster AUC hi', r['cluster_auc']['ci95'][1], PUBLISHED_CLUSTER_AUC[1])

    band_ref = json.loads((OUT_VAL / '11_per_band_macro_auc.json').read_text())
    for b in BAND_NAMES:
        mine = r['table_II_auc'][b]
        same(f'T2 {b}', mine['point'], band_ref[b]['point'])
        same(f'T2 {b} lo', mine['ci95'][0], band_ref[b]['ci'][0])
        same(f'T2 {b} hi', mine['ci95'][1], band_ref[b]['ci'][1])
        rows.append((f'T2 {b} valid draws', mine['n_valid_boot'], band_ref[b]['n_valid_boot'],
                     mine['n_valid_boot'] == band_ref[b]['n_valid_boot']))

    ref = json.loads((OUT_VAL / 'review_closeout_metrics.json').read_text())
    for b in BAND_NAMES:
        mine, pub = r['table_III'][b], ref['item7_per_band_temperature'][b]
        for k in ('ece_uncal', 'ece_global_temp', 'ece_per_band_temp', 'delta_perband_minus_global'):
            same(f'T3 {b} {k}', mine[k], pub[k], 6)
        for k in ('ece_uncal_ci', 'ece_global_temp_ci', 'ece_per_band_temp_ci', 'delta_ci'):
            same(f'T3 {b} {k} lo', mine[k][0], pub[k][0], 6)
            same(f'T3 {b} {k} hi', mine[k][1], pub[k][1], 6)
    h, vb = ref['headline'], r['section_VB']
    for k in ('macro_ece_uncal', 'macro_ece_cal', 'errdet_auc_disagreement', 'errdet_auc_entropy'):
        same(f'V-B {k}', vb[k]['point'], h[k]['point'], 6)
        same(f'V-B {k} lo', vb[k]['ci95'][0], h[k]['ci'][0], 6)
        same(f'V-B {k} hi', vb[k]['ci95'][1], h[k]['ci'][1], 6)

    a11 = json.loads((OUT_VAL / '11_confound_and_trend_tests.json').read_text())['band_level_trends']
    same('ECE slope', r['ece_band_slope']['slope_per_decade'], a11['ece_slope_per_decade'], 6)
    same('ECE slope lo', r['ece_band_slope']['ci95'][0], a11['ece_slope_per_decade_ci'][0], 6)
    same('ECE slope hi', r['ece_band_slope']['ci95'][1], a11['ece_slope_per_decade_ci'][1], 6)
    return rows


def _strip(o):
    return {k: v for k, v in o.items() if not k.startswith('_')}


def main() -> int:
    as_submitted = run('cal')
    rows = receipts(as_submitted)
    bad = [r for r in rows if not r[3]]
    print(f'RECEIPT  CAL weights vs published: {len(rows) - len(bad)}/{len(rows)} reproduce')
    for label, mine, pub, _ in bad:
        print(f'  FAIL  {label:<36s} mine {mine:.6f}   published {pub:.6f}')
    if bad:
        print('Procedure does not reproduce the published values; VAL numbers not written.')
        return 1

    corrected = run('val')
    e = corrected['_arrays']
    np.savez_compressed(OUT_FIG_ARRAYS, y_test=y['test'], age_test=age['test'],
                        p_ens_test=e['p_test'], p_test_c=e['p_test_c'],
                        **{f'{m}_p_test': members[m]['test'] for m in ORDER})

    out = dict(
        meta=dict(purpose=__doc__.strip().splitlines()[0], seed=SEED, n_boot=N_BOOT,
                  ece_bins=CAL.DEFAULT_N_BINS, source=str(CACHE.relative_to(ROOT)),
                  receipt=f'{len(rows)}/{len(rows)} published values reproduced under CAL weights'),
        validation_weights=_strip(corrected),
        calibration_weights_as_submitted=_strip(as_submitted))
    OUT_JSON.write_text(json.dumps(out, indent=1))

    c, a = corrected, as_submitted
    print(f'\nweights  CAL {[round(v, 4) for v in a["weights"].values()]}'
          f'  ->  VAL {[round(v, 4) for v in c["weights"].values()]}')
    print(f'equal-weight soft vote, final members: {c["equal_weight_macro_auc"]:.4f}')
    print(f'\n{"quantity":<34s}{"CAL (submitted)":>18s}{"VAL (corrected)":>18s}')

    def line(lbl, x, z):
        print(f'{lbl:<34s}{x:>18.4f}{z:>18.4f}' + ('' if round(x, 4) == round(z, 4) else '   *'))

    for k in ('macro_auc', 'fmax', 'macro_auprc'):
        line(f'ensemble {k}', a['table_I']['ensemble'][k]['point'], c['table_I']['ensemble'][k]['point'])
        for j, s in ((0, 'lo'), (1, 'hi')):
            line(f'  CI {s}', a['table_I']['ensemble'][k]['ci95'][j], c['table_I']['ensemble'][k]['ci95'][j])
        line(f'delta {k}', a['table_I']['delta'][k]['mean'], c['table_I']['delta'][k]['mean'])
        for j, s in ((0, 'lo'), (1, 'hi')):
            line(f'  CI {s}', a['table_I']['delta'][k]['ci95'][j], c['table_I']['delta'][k]['ci95'][j])
    for cls in SUPER:
        line(f'AUC {cls}', a['table_I']['per_class'][cls]['point'], c['table_I']['per_class'][cls]['point'])
    for j, s in ((0, 'lo'), (1, 'hi')):
        line(f'cluster AUC CI {s}', a['cluster_auc']['ci95'][j], c['cluster_auc']['ci95'][j])
    for b in BAND_NAMES:
        line(f'band AUC {b}', a['table_II_auc'][b]['point'], c['table_II_auc'][b]['point'])
    for b in BAND_NAMES:
        for k in ('ece_uncal', 'ece_global_temp', 'ece_per_band_temp', 'delta_perband_minus_global'):
            line(f'T3 {b} {k}', a['table_III'][b][k], c['table_III'][b][k])
    for k in ('macro_ece_uncal', 'macro_ece_cal', 'errdet_auc_disagreement', 'errdet_auc_entropy'):
        line(k, a['section_VB'][k]['point'], c['section_VB'][k]['point'])
    line('ECE band slope', a['ece_band_slope']['slope_per_decade'], c['ece_band_slope']['slope_per_decade'])
    print(f'\n0.5 decisions changed by temperature scaling: '
          f'{c["section_VB"]["decision_changes_at_half"]} of {c["section_VB"]["n_decisions"]}')
    print(f'wrote {OUT_JSON.relative_to(ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
