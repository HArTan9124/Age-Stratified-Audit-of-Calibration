"""Split-conformal prediction with an honest small-sample rule.

The single implementation. Nine call sites each carried their own copy of
`conformal_thresholds`, all nine sharing both defects below, and all nine now
delegate here:

    analysis/11_confound_signal_quality_and_trend_tests.py
    analysis/13_multiseed_replication.py
    analysis/14_full_ensemble_multiseed.py
    papers/Conference_Paper_Template/scripts/review_checks.py
    notebooks/05_Calibration_and_Uncertainty.ipynb          cell 16
    notebooks/11_Confound_Control_and_Trend_Tests.ipynb     cell 8
    notebooks/13_MultiSeed_Replication.ipynb                cell 10
    notebooks/14_Full_Ensemble_MultiSeed.ipynb              cell 10
    notebooks/Revision_M1_M2.ipynb                          cell 51

Each keeps the released rule beside this one, under the explicit name
`conformal_thresholds_as_released`, so the submitted numbers stay reproducible
and cannot be mistaken for new ones. Nine copies that looked like nine
independent code paths were one error with nine faces; that is the thing this
module exists to prevent, as much as the arithmetic itself.

What was wrong
--------------
Every copy computed the quantile level as

    qlevel = min(1.0, ceil((n + 1) * (1 - alpha)) / n)

The `min(1.0, ...)` is the defect. Split conformal needs the
`ceil((n+1)(1-alpha))`-th order statistic of the n calibration scores. When
`ceil((n+1)(1-alpha)) > n` that order statistic does not exist: the conformal
quantile is `+inf`, and the only valid prediction set is one that always contains
the label. Clipping to 1.0 silently substitutes `max(scores)` instead, which is
strictly *anti*-conservative -- it is the largest observed score, not an
unbounded one -- so the cell under-covers while reporting a nominal 1-alpha
guarantee.

The condition is purely arithmetic. A finite quantile exists iff

    ceil((n + 1) * (1 - alpha)) <= n        i.e.  n >= ceil(1/alpha) - 1

At alpha = 0.10 that means n >= 9. In the released run three of the twenty
(age band, class) calibration cells had n = 8 -- `<40` MI, STTC and HYP -- so all
three were degenerate and all three were silently clipped.

The second defect
-----------------
`np.quantile(s, k / n, method='higher')` does not return the k-th smallest score.
numpy indexes at `ceil((n - 1) * k/n) == k`, which is the (k + 1)-th smallest,
so the released rule was off by one whenever k < n. The error is one-sided --
a larger score, hence a lower threshold and a larger prediction set -- so
validity survived but the sets were inflated, badly in cells with a long upper
tail (40-65 HYP: threshold 0.014 where it should be 0.056). It is exact when
k == n, which is why the n=9 and n=17 boundary cells looked right and why the
defect outlived three rounds of review. Found by B. Mathunjwa, 11 Dec 2026, in
the first corrected version of this module, which had carried the expression
over unexamined.

What this module does instead
-----------------------------
`conformal_quantile` returns `inf` for a degenerate cell and says so. Callers
get `ConformalCell` records carrying n, the required order statistic, whether the
cell was degenerate, and the resulting threshold, so a degenerate cell cannot
pass unnoticed into a reported number. `per_class_thresholds(..., strict=True)`
raises rather than returning a quietly meaningless threshold.

A threshold of `-inf` means "always include this class". That is the correct,
useless answer, and reporting it as such is the point: it shows the procedure has
no information at that sample size rather than manufacturing some.

References
----------
Vovk, Gammerman & Shafer (2005), Algorithmic Learning in a Random World --
Mondrian / category-conditional conformal prediction.
Angelopoulos & Bates (2021), A Gentle Introduction to Conformal Prediction,
Eq. (1) and the finite-sample correction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ['DEFAULT_ALPHA', 'min_n_for_finite_quantile', 'conformal_quantile',
           'ConformalCell', 'per_class_thresholds', 'ThresholdSet',
           'apply_thresholds', 'largest_feasible_alpha',
           'evaluate_sets', 'SetReport', 'infeasible_cells', 'required_order_statistic']

DEFAULT_ALPHA = 0.10


def min_n_for_finite_quantile(alpha: float = DEFAULT_ALPHA) -> int:
    """Smallest calibration count admitting a finite conformal quantile.

    Finite iff ceil((n+1)(1-alpha)) <= n. Equivalently n >= ceil(1/alpha) - 1.

    >>> min_n_for_finite_quantile(0.10)
    9
    >>> min_n_for_finite_quantile(0.05)
    19
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f'alpha must be in (0, 1), got {alpha}')
    return math.ceil(1.0 / alpha) - 1


def required_order_statistic(n: int, alpha: float = DEFAULT_ALPHA) -> int:
    """The rank k such that the conformal quantile is the k-th smallest score."""
    return math.ceil((n + 1) * (1.0 - alpha))


def largest_feasible_alpha(n: int) -> float:
    """Smallest alpha this n can support, i.e. the tightest honest guarantee.

    Returns the alpha at which ceil((n+1)(1-alpha)) == n. Below this the cell is
    degenerate. Useful when reporting what a small cell *could* have claimed.

    >>> round(largest_feasible_alpha(8), 4)
    0.1111
    """
    if n < 1:
        return 1.0
    return 1.0 / (n + 1)


@dataclass
class ConformalCell:
    """One (group, class) calibration cell and the threshold it yields."""
    n: int
    alpha: float
    k_required: int
    degenerate: bool
    quantile: float          # non-conformity quantile; inf when degenerate
    threshold: float         # include class iff p >= threshold; -inf when degenerate
    label: str = ''

    @property
    def note(self) -> str:
        if self.n == 0:
            return f'empty cell (n=0): no calibration positives, class always included'
        if self.degenerate:
            return (f'DEGENERATE: n={self.n} but the rule needs the {self.k_required}-th '
                    f'order statistic; conformal quantile is +inf, so the class is always '
                    f'included. A finite quantile at alpha={self.alpha:g} needs '
                    f'n>={min_n_for_finite_quantile(self.alpha)}; this cell could only '
                    f'support alpha>={largest_feasible_alpha(self.n):.4f}.')
        return f'ok: n={self.n}, using order statistic {self.k_required}'


def conformal_quantile(scores: np.ndarray, alpha: float = DEFAULT_ALPHA) -> ConformalCell:
    """Finite-sample-corrected conformal quantile of `scores`, honestly.

    The quantile is the k-th smallest score, k = ceil((n+1)(1-alpha)).

    >>> s = np.arange(1.0, 45.0)                 # n = 44, k = 41
    >>> c = conformal_quantile(s, 0.10)
    >>> c.k_required, c.quantile                 # must be the 41st, not the 42nd
    (41, 41.0)
    >>> conformal_quantile(np.arange(1.0, 10.0), 0.10).quantile   # n = 9, k = 9
    9.0
    >>> conformal_quantile(np.arange(1.0, 9.0), 0.10).degenerate  # n = 8
    True


    `scores` are non-conformity scores of the calibration points for one cell
    (here `1 - p` over the true positives, so a confident true positive conforms).

    Returns a ConformalCell. When the cell cannot support `alpha`, `quantile` is
    `inf` and `threshold` is `-inf`, which includes the class unconditionally --
    the correct answer, not a usable one.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    n = s.size
    k = required_order_statistic(n, alpha)
    if n == 0 or k > n:
        return ConformalCell(n=n, alpha=alpha, k_required=k, degenerate=True,
                             quantile=math.inf, threshold=-math.inf)
    # The k-th smallest score, taken directly.
    #
    # Do NOT write this as np.quantile(s, k / n, method='higher'). That is what
    # the released code did, and it is off by one whenever k < n: numpy indexes
    # at ceil((n-1) * k/n) == k, which is the (k+1)-th smallest. The error is
    # one-sided -- it returns a larger score, hence a lower threshold and a
    # larger prediction set -- so validity survives but the sets are inflated,
    # badly in cells whose score distribution has a long upper tail (40-65 HYP:
    # threshold 0.014 instead of 0.056). It hides when k == n, which is why the
    # n=9 and n=17 boundary cells looked fine. Found by B. Mathunjwa, 11 Dec 2026.
    qhat = float(np.partition(s, k - 1)[k - 1])
    return ConformalCell(n=n, alpha=alpha, k_required=k, degenerate=False,
                         quantile=qhat, threshold=1.0 - qhat)


@dataclass
class ThresholdSet:
    """Per-class thresholds for one group, with every cell's diagnostics kept."""
    thresholds: np.ndarray
    cells: list[ConformalCell]
    group: str = ''
    class_names: list[str] = field(default_factory=list)

    @property
    def degenerate_classes(self) -> list[str]:
        return [c.label or str(i) for i, c in enumerate(self.cells) if c.degenerate]

    @property
    def any_degenerate(self) -> bool:
        return any(c.degenerate for c in self.cells)

    @property
    def min_set_size(self) -> int:
        """Lower bound on |S| forced by degenerate cells alone."""
        return sum(c.degenerate for c in self.cells)

    def report(self) -> str:
        head = f'[{self.group or "all"}]'
        lines = [f'{head} thresholds: ' +
                 ', '.join(f'{c.label or i}='
                           + ('ALWAYS' if c.degenerate else f'{c.threshold:.3f}')
                           for i, c in enumerate(self.cells))]
        for c in self.cells:
            if c.degenerate:
                lines.append(f'  {head} {c.label}: {c.note}')
        if self.any_degenerate:
            lines.append(f'  {head} -> |S| >= {self.min_set_size} for every record in this group')
        return '\n'.join(lines)


def per_class_thresholds(p_cal: np.ndarray, y_cal: np.ndarray,
                         alpha: float = DEFAULT_ALPHA, *,
                         class_names: list[str] | None = None,
                         group: str = '', strict: bool = False) -> ThresholdSet:
    """Split-conformal threshold per class, targeting per-class sensitivity 1-alpha.

    For class k, score the calibration records that are truly positive for k with
    `1 - p`, then take the finite-sample-corrected quantile. Predict class k on a
    test record iff `p >= threshold[k]`.

    strict=True raises if any cell is degenerate, for callers that must not
    silently report a threshold with no guarantee behind it.
    """
    p_cal = np.asarray(p_cal, dtype=np.float64)
    y_cal = np.asarray(y_cal)
    if p_cal.shape != y_cal.shape:
        raise ValueError(f'p_cal {p_cal.shape} and y_cal {y_cal.shape} must match')
    n_classes = p_cal.shape[1]
    names = list(class_names) if class_names is not None else [str(k) for k in range(n_classes)]
    if len(names) != n_classes:
        raise ValueError(f'{len(names)} class names for {n_classes} classes')

    cells = []
    for k in range(n_classes):
        cell = conformal_quantile(1.0 - p_cal[y_cal[:, k] == 1, k], alpha)
        cell.label = names[k]
        cells.append(cell)

    ts = ThresholdSet(thresholds=np.array([c.threshold for c in cells]),
                      cells=cells, group=group, class_names=names)
    if strict and ts.any_degenerate:
        raise ValueError(
            f'group {group!r}: degenerate conformal cells {ts.degenerate_classes} at '
            f'alpha={alpha:g}. ' + '; '.join(c.note for c in cells if c.degenerate))
    return ts


def apply_thresholds(p: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Prediction sets as a 0/1 matrix. A -inf threshold includes the class always."""
    return (np.asarray(p, dtype=np.float64) >= np.asarray(thresholds)).astype(np.int8)


# --------------------------------------------------------------- reporting
# Set size alone is not interpretable. Two things inflate it for reasons that
# are not model uncertainty: a degenerate cell, which adds a whole class to
# every record; and comorbidity, because a patient with more true diagnoses
# needs a larger set to cover them. The decomposition below separates all three.
#
# NAMING, because two runs used one word for two quantities: B. Mathunjwa's
# `conformal_fixed.report` calls `|S| - |Y|` "excess"; an earlier version of this
# module used the same word for `|S \ Y|`. They differ by the missed-label count
# `|Y \ S|` (0.11-0.15 per record here), so they are kept as separate fields with
# separate names and `net_excess` is the one that lines up with his JSON.
# Likewise his `full_cov_lab` divides by the records that HAVE a label; 40 of the
# 2198 TEST records have none and are trivially covered, so including them
# inflates the rate. `full_cov_labelled` here now matches his denominator and
# `full_cov_all` keeps the other one.

@dataclass
class SetReport:
    """What a prediction-set evaluation has to state, not just mean |S|."""
    n_records: int
    set_size: float                  # mean |S|
    excess_set_size: float           # mean |S \ Y|, the false-positive load
    missed_set_size: float           # mean |Y \ S|, the labels the set drops
    net_excess: float                # mean |S| - |Y|; == B. Mathunjwa's "excess"
    n_labels: float                  # mean |Y|, the comorbidity load
    full_cov_labelled: float         # of records WITH a label, fraction whose S covers all of them
    full_cov_all: float              # the same over every record, zero-label ones included
    n_labelled: int                  # denominator of full_cov_labelled
    per_class_coverage: dict         # class -> P(k in S | k is a true label)
    per_class_n_pos: dict            # class -> number of test positives behind that rate
    group: str = ''

    def report(self) -> str:
        head = f'[{self.group or "all"}]'
        cov = ', '.join(
            f'{k}={v:.3f}' + (f' (n={self.per_class_n_pos[k]})' if self.per_class_n_pos[k] < 30 else '')
            for k, v in self.per_class_coverage.items())
        return (f'{head} n={self.n_records}  |S|={self.set_size:.3f} '
                f'= labels {self.n_labels:.3f} + FP {self.excess_set_size:.3f} '
                f'- missed {self.missed_set_size:.3f}  (net {self.net_excess:+.3f})  '
                f'full-cov={self.full_cov_labelled:.3f} of {self.n_labelled} labelled\n'
                f'  {head} per-class sensitivity: {cov}')


def evaluate_sets(sets: np.ndarray, y_true: np.ndarray, *,
                  class_names: list[str] | None = None,
                  group: str = '') -> SetReport:
    """Score prediction sets against the labels.

    `sets` and `y_true` are both (n_records, n_classes) 0/1.

    |S| decomposes exactly as `n_labels + excess_set_size - missed_set_size`,
    and `net_excess` is the middle two combined. Reporting the decomposition
    rather than |S| alone is what keeps two different things from reading as
    model uncertainty: a degenerate cell, which adds a whole class to every
    record where it is absent, and comorbidity, which raises |S| simply because
    there is more to cover. On this data the second is not negligible -- mean |Y|
    rises from 1.09 in the `<40` band to 1.50 in `80+`, about 31% of the global
    |S| gradient -- so an age claim stated on |S| is partly a claim about how
    many diagnoses older patients carry.

    `per_class_coverage` is the empirical version of the guarantee the procedure
    actually targets -- P(k in S | y_k = 1) >= 1 - alpha -- so it is the only
    coverage number that can be compared against 1 - alpha. Its denominator is
    the test positives for k, which is small in exactly the cells that were
    degenerate at calibration, hence `per_class_n_pos` alongside it.

    >>> s = np.array([[1, 0], [1, 1]]); y = np.array([[1, 0], [0, 1]])
    >>> r = evaluate_sets(s, y, class_names=['a', 'b'])
    >>> r.set_size, r.excess_set_size, r.full_cov_labelled
    (1.5, 0.5, 1.0)
    >>> r.per_class_coverage['a'], r.per_class_n_pos['a']
    (1.0, 1)
    >>> r.set_size == r.n_labels + r.excess_set_size - r.missed_set_size
    True

    A zero-label record is trivially covered, so it is excluded from
    `full_cov_labelled` and kept in `full_cov_all`:

    >>> z = evaluate_sets(np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]]))
    >>> z.full_cov_labelled, z.full_cov_all, z.n_labelled
    (0.0, 0.5, 1)
    """
    sets = np.asarray(sets).astype(bool)
    y_true = np.asarray(y_true).astype(bool)
    if sets.shape != y_true.shape:
        raise ValueError(f'sets {sets.shape} and y_true {y_true.shape} must match')
    n_records, n_classes = sets.shape
    names = list(class_names) if class_names is not None else [str(k) for k in range(n_classes)]
    if len(names) != n_classes:
        raise ValueError(f'{len(names)} class names for {n_classes} classes')

    covered = ~(y_true & ~sets)                      # a true label missing from S
    has_label = y_true.any(axis=1)
    cov, npos = {}, {}
    for k, name in enumerate(names):
        pos = y_true[:, k]
        npos[name] = int(pos.sum())
        cov[name] = float(sets[pos, k].mean()) if npos[name] else float('nan')

    return SetReport(
        n_records=n_records,
        set_size=float(sets.sum(axis=1).mean()),
        excess_set_size=float((sets & ~y_true).sum(axis=1).mean()),
        missed_set_size=float((y_true & ~sets).sum(axis=1).mean()),
        net_excess=float(sets.sum(axis=1).mean() - y_true.sum(axis=1).mean()),
        n_labels=float(y_true.sum(axis=1).mean()),
        full_cov_labelled=(float(covered[has_label].all(axis=1).mean())
                           if has_label.any() else float('nan')),
        full_cov_all=float(covered.all(axis=1).mean()),
        n_labelled=int(has_label.sum()),
        per_class_coverage=cov,
        per_class_n_pos=npos,
        group=group,
    )


def infeasible_cells(y_cal: np.ndarray, groups: dict, *,
                     alpha: float = DEFAULT_ALPHA,
                     class_names: list[str] | None = None) -> list[dict]:
    """Every (group, class) calibration cell that cannot support `alpha`.

    `groups` maps a group name to a boolean mask over the calibration records.
    Returns one record per degenerate cell, which is the table a paper needs in
    order to say which cells carried no guarantee and why -- the condition is
    arithmetic in n alone, so it can be stated before any model is fitted.
    """
    y_cal = np.asarray(y_cal)
    n_classes = y_cal.shape[1]
    names = list(class_names) if class_names is not None else [str(k) for k in range(n_classes)]
    need = min_n_for_finite_quantile(alpha)
    out = []
    for gname, mask in groups.items():
        yg = y_cal[np.asarray(mask)]
        for k, cname in enumerate(names):
            n = int(yg[:, k].sum())
            if n >= need:
                continue
            out.append({
                'group': gname, 'class': cname, 'n_positives': n,
                'k_required': required_order_statistic(n, alpha),
                'n_required_for_alpha': need,
                'largest_feasible_alpha': round(largest_feasible_alpha(n), 4),
                'alpha': alpha,
            })
    return out
