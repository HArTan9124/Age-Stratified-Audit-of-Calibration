"""Turning probabilities into label decisions, with the rule always named.

Why this module exists
----------------------
The manuscript reports a quantity called "exact-match accuracy" and the released
code computed it three different ways, under that one name:

    analysis/11:365            (p >= 0.5)                       fixed, untuned
    analysis/13:313 and 14:371 (p >= global conformal threshold) alpha-dependent
    notebooks/03 cell 28       validation-tuned per-class thresholds

Three rules, three sets of numbers, one label. Table II's column and Table VI
quote the first, Table II's footnote quotes the third, and the multi-seed
replication tables quote the second -- so a reader comparing them is comparing
different experiments. This was the second of the three defects found in review.

The fix is not a better default. It is that `rule` is a required argument with no
default anywhere in this module, so "exact-match" cannot be computed without
saying which rule produced it, and the answer carries the rule's name with it.

Which rule is appropriate
-------------------------
`FIXED_HALF` is the only one of the three that supports an age comparison
without further argument: it is untuned, identical across bands, and -- because
per-class temperature scaling is strictly monotone -- invariant to the
calibration step, so a difference between bands cannot be an artefact of
calibration. `CONFORMAL` moves with alpha and with the calibration cell sizes,
which is exactly what the age analysis is trying to measure, so using it to
score accuracy mixes the measurement into the measured. `TUNED` was fitted on
VALIDATION and is reported in a footnote without that being stated.
"""
from __future__ import annotations

import numpy as np

__all__ = ['FIXED_HALF', 'CONFORMAL', 'TUNED', 'RULES', 'binarize', 'exact_match',
           'Decisions']

FIXED_HALF = 'fixed_0.5'
CONFORMAL = 'conformal_threshold'
TUNED = 'validation_tuned'
RULES = (FIXED_HALF, CONFORMAL, TUNED)


class Decisions(np.ndarray):
    """A 0/1 decision matrix that remembers which rule produced it."""

    def __new__(cls, arr, rule: str, thresholds=None):
        obj = np.asarray(arr).view(cls)
        obj.rule = rule
        obj.thresholds = None if thresholds is None else np.asarray(thresholds)
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.rule = getattr(obj, 'rule', None)
        self.thresholds = getattr(obj, 'thresholds', None)


def binarize(p: np.ndarray, rule: str, *, thresholds=None) -> Decisions:
    """Label decisions from probabilities under a named rule.

    `rule` is required. `thresholds` is required for every rule except
    FIXED_HALF, and rejected for it, so a tuned or conformal threshold can
    never be passed by accident and then forgotten.

    >>> p = np.array([[0.6, 0.4], [0.2, 0.9]])
    >>> d = binarize(p, FIXED_HALF)
    >>> d.tolist(), d.rule
    ([[1, 0], [0, 1]], 'fixed_0.5')
    >>> binarize(p, CONFORMAL, thresholds=[0.3, 0.5]).tolist()
    [[1, 0], [0, 1]]
    >>> binarize(p, FIXED_HALF, thresholds=[0.3, 0.5])
    Traceback (most recent call last):
        ...
    ValueError: rule 'fixed_0.5' takes no thresholds; it is the fixed 0.5 rule
    >>> binarize(p, CONFORMAL)
    Traceback (most recent call last):
        ...
    ValueError: rule 'conformal_threshold' requires thresholds
    >>> binarize(p, 'whatever')
    Traceback (most recent call last):
        ...
    ValueError: unknown rule 'whatever'; use one of ('fixed_0.5', 'conformal_threshold', 'validation_tuned')
    """
    if rule not in RULES:
        raise ValueError(f'unknown rule {rule!r}; use one of {RULES}')
    p = np.asarray(p, dtype=np.float64)
    if rule == FIXED_HALF:
        if thresholds is not None:
            raise ValueError(f'rule {rule!r} takes no thresholds; it is the fixed 0.5 rule')
        t = np.full(p.shape[1], 0.5)
    else:
        if thresholds is None:
            raise ValueError(f'rule {rule!r} requires thresholds')
        t = np.asarray(thresholds, dtype=np.float64)
        if t.shape != (p.shape[1],):
            raise ValueError(f'thresholds {t.shape} do not match {p.shape[1]} classes')
    return Decisions((p >= t).astype(np.int8), rule, t)


def exact_match(p: np.ndarray, y: np.ndarray, rule: str, *, thresholds=None) -> Decisions:
    """Per-record exact match of the full label vector, under a named rule.

    Returns a 0/1 vector carrying `.rule`, so a figure or table built from it can
    state which rule it used. Take `.mean()` for the accuracy.

    >>> p = np.array([[0.6, 0.4], [0.2, 0.9]]); y = np.array([[1, 0], [1, 1]])
    >>> e = exact_match(p, y, FIXED_HALF)
    >>> e.tolist(), float(e.mean()), e.rule
    ([1, 0], 0.5, 'fixed_0.5')
    """
    y = np.asarray(y)
    d = binarize(p, rule, thresholds=thresholds)
    return Decisions((np.asarray(d) == y).all(axis=1).astype(np.int8), rule, d.thresholds)
