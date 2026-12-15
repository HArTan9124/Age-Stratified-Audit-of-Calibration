"""One OLS, with heteroskedasticity-robust standard errors.

`analysis/11` and `analysis/15` both fit the same age-slope regressions and
both used to carry their own copy of this routine. Carrying one copy per script
is how a single arithmetic error reached the manuscript through four
independent-looking code paths once already (see `conformal.py`), so there is
one implementation here and the scripts import it.

HC0 is White's estimator with no small-sample correction, which is what the
manuscript's Methods section states.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ['ols']


def ols(y, X, names) -> dict:
    """Plain OLS with HC0 (heteroskedasticity-robust) standard errors.

    y     : (n,) outcome.
    X     : sequence of (n,) regressors; the intercept is added here.
    names : one name per regressor, in the same order.

    Returns {name: {beta, se, t, p}}, including 'const'.

    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=400)
    >>> fit = ols(3.0 + 2.0 * x, [x], ['x'])
    >>> round(fit['x']['beta'], 9), round(fit['const']['beta'], 9)
    (2.0, 3.0)
    >>> sorted(fit)
    ['const', 'x']
    """
    y = np.asarray(y, dtype=np.float64)
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, dtype=np.float64) for c in X])
    names = ['const'] + list(names)
    if X.shape[1] != len(names):
        raise ValueError(f'{X.shape[1]} columns for {len(names)} names')
    XtXi = np.linalg.pinv(X.T @ X)
    beta = XtXi @ X.T @ y
    resid = y - X @ beta
    S = (X * resid[:, None]).T @ (X * resid[:, None])
    V = XtXi @ S @ XtXi
    se = np.sqrt(np.diag(V))
    tt = beta / se
    dof = len(y) - X.shape[1]
    p = 2 * stats.t.sf(np.abs(tt), dof)
    return {n: dict(beta=float(b), se=float(s), t=float(t_), p=float(p_))
            for n, b, s, t_, p_ in zip(names, beta, se, tt, p)}
