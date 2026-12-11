"""Drop-in replacement for the conformal code in NB05 (Modules 8-9), NB13 and NB14.

What it fixes
-------------
1. The old code computed  qlevel = min(1.0, ceil((n+1)(1-alpha))/n)  and took
   np.quantile(s, qlevel, method='higher').  When ceil((n+1)(1-alpha)) > n
   (n <= 8 at alpha = 0.10) that silently returns the MAXIMUM calibration score,
   which does not carry the 1-alpha finite-sample guarantee.  The valid split-conformal
   rule is: the threshold is +inf, i.e. the label is ALWAYS included.  This module
   does that and records which cells were infeasible.
2. The order statistic is taken by rank (k-th smallest score), not via
   np.quantile interpolation, so NB10's default-'linear' variant cannot creep back in.
3. Coverage is reported per class, per band, over positives -- the quantity the
   procedure actually targets -- alongside full-set coverage, which excludes
   records with no superclass label instead of counting them as covered.

Scores: s = 1 - p_k on calibration records that are positive for class k
(the paper's per-class, positives-only construction).  Class k enters the
prediction set of a test record when p_k >= 1 - qhat_k.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ClassThreshold:
    p_threshold: float        # include class when p >= p_threshold; -inf = always include
    n_cal_pos: int
    rank: int                 # k = ceil((n+1)(1-alpha))
    infeasible: bool          # rank > n  -> guarantee forces "always include"


@dataclass
class ConformalFit:
    alpha: float
    thresholds: list[ClassThreshold] = field(default_factory=list)

    @property
    def p_thr(self) -> np.ndarray:
        return np.array([t.p_threshold for t in self.thresholds])


def class_threshold(p_pos: np.ndarray, alpha: float) -> ClassThreshold:
    """Valid split-conformal threshold for one class from its calibration positives."""
    s = np.sort(1.0 - np.asarray(p_pos, dtype=float))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    if n == 0 or k > n:
        return ClassThreshold(-np.inf, n, k, True)
    qhat = s[k - 1]                       # k-th smallest non-conformity score
    return ClassThreshold(1.0 - qhat, n, k, False)


def fit(p_cal: np.ndarray, y_cal: np.ndarray, alpha: float = 0.10) -> ConformalFit:
    out = ConformalFit(alpha)
    for k in range(y_cal.shape[1]):
        out.thresholds.append(class_threshold(p_cal[y_cal[:, k] == 1, k], alpha))
    return out


def fit_mondrian(p_cal, y_cal, band_cal, alpha=0.10) -> dict[str, ConformalFit]:
    return {b: fit(p_cal[band_cal == b], y_cal[band_cal == b], alpha)
            for b in pd_unique(band_cal)}


def predict_sets(p: np.ndarray, fit_: ConformalFit) -> np.ndarray:
    return (p >= fit_.p_thr).astype(int)


def predict_sets_mondrian(p, band, fits: dict[str, ConformalFit]) -> np.ndarray:
    out = np.zeros_like(p, dtype=int)
    for b, f in fits.items():
        m = band == b
        out[m] = predict_sets(p[m], f)
    return out


def report(pred: np.ndarray, y: np.ndarray, band: np.ndarray, classes, label: str = ''):
    """Per-band: set size, excess set size, per-class coverage over positives,
    full-set coverage on labelled records only."""
    rows = []
    for b in pd_unique(band):
        m = band == b
        P, Y = pred[m], y[m]
        labelled = Y.sum(1) > 0
        row = dict(scheme=label, band=b, n=int(m.sum()),
                   set_size=float(P.sum(1).mean()),
                   excess_set_size=float((P.sum(1) - Y.sum(1)).mean()),
                   full_cov_labelled=float((P[labelled] >= Y[labelled]).all(1).mean()),
                   n_unlabelled=int((~labelled).sum()))
        for k, c in enumerate(classes):
            pos = Y[:, k] == 1
            row[f'cov_{c}'] = float(P[pos, k].mean()) if pos.any() else np.nan
            row[f'npos_{c}'] = int(pos.sum())
        rows.append(row)
    return rows


def infeasible_cells(fits: dict[str, ConformalFit], classes) -> list[str]:
    return [f'{b}/{c} (n={t.n_cal_pos}, rank={t.rank})'
            for b, f in fits.items() for c, t in zip(classes, f.thresholds) if t.infeasible]


def pd_unique(a):
    seen, out = set(), []
    for x in a:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


# ---------------------------------------------------------------- self-test
if __name__ == '__main__':
    rng = np.random.default_rng(0)
    alpha = 0.10
    # 1) the n=8 edge case: guarantee forces always-include
    t = class_threshold(rng.uniform(size=8), alpha)
    assert t.infeasible and t.p_threshold == -np.inf, t
    t9 = class_threshold(rng.uniform(size=9), alpha)
    assert not t9.infeasible and t9.rank == 9
    # 2) marginal coverage over many calibration draws, small and large n
    for n in (8, 9, 12, 30, 200):
        cov = []
        for _ in range(4000):
            cal = rng.beta(2, 1, size=n)          # positives' probabilities
            tst = rng.beta(2, 1, size=50)
            thr = class_threshold(cal, alpha).p_threshold
            cov.append((tst >= thr).mean())
        print(f'n={n:4d}  mean coverage {np.mean(cov):.3f}  (target >= {1-alpha:.2f})')
        assert np.mean(cov) >= 1 - alpha - 0.005
    # 3) the old clipped rule at n=8, for comparison
    cov_old = []
    for _ in range(4000):
        cal = rng.beta(2, 1, size=8); tst = rng.beta(2, 1, size=50)
        cov_old.append((tst >= cal.min()).mean())
    print(f'old clipped rule, n=8: mean coverage {np.mean(cov_old):.3f}  (below target)')
    print('self-test passed')
