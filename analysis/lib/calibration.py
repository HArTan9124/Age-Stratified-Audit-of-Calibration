"""Expected calibration error, with one binning convention and no silent drops.

Why this module exists
----------------------
Three copies of ECE existed, two of them differing:

    analysis/11:438           `calib_stats`, 15 bins, np.digitize(..., right=True)
    notebooks/10 cell 10      `compute_ece`, 10 bins, explicit (lower, upper]
    notebooks/Revision_M1_M2  `compute_ece`, same as NB10

`compute_ece`'s first bin is the half-open `(0.0, 0.1]`, so a probability of
exactly 0.0 falls in no bin at all. Its mass is dropped from the weighted sum
rather than being assigned anywhere, which understates ECE. On a constructed
case -- p = [0, 0, 0, 1] against y = [0, 1, 0, 0] -- it returns 0.25 where the
correct value is 0.50, because three of the four records vanish.

The reported numbers are unaffected: a sigmoid of a finite logit is never
exactly 0, and there are no exact zeros in either the raw or the calibrated TEST
probabilities. It is a latent bug, not an erratum. It is fixed here because the
next pipeline to feed it hard 0/1 scores would lose mass with no warning.

The bin count is the thing that actually mattered
-------------------------------------------------
`analysis/11` uses 15 bins and NB10 uses 10, and ECE is not invariant to that:
the `<40` band reads 0.0445 at 15 bins and 0.0400 at 10. Both were called "ECE"
in the same project. The manuscript's figures come from the 15-bin version, so
15 is the default here, and `n_bins` is recorded in every result so a number can
never again be compared across bin counts without that being visible.

Agreement
---------
At 15 bins this module reproduces B. Mathunjwa's independent `ece()` exactly
(max |diff| 0.0 across all four bands, both calibrated and uncalibrated). His
version omits `right=True`; on this data the two edge conventions agree, because
no probability lands exactly on a bin edge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ['DEFAULT_N_BINS', 'ece', 'macro_ece', 'ECEResult']

DEFAULT_N_BINS = 15


@dataclass
class ECEResult:
    """An ECE value that carries the choices behind it."""
    value: float
    n_bins: int
    n_records: int
    n_classes: int
    per_class: list
    occupied_bins: int
    group: str = ''

    def __float__(self) -> float:
        return self.value

    def report(self) -> str:
        return (f'[{self.group or "all"}] ECE={self.value:.4f} '
                f'({self.n_bins} bins, {self.occupied_bins} occupied, '
                f'n={self.n_records}, macro over {self.n_classes} classes)')


def ece(y_true: np.ndarray, p: np.ndarray, n_bins: int = DEFAULT_N_BINS) -> float:
    """One-class expected calibration error over equal-width bins.

    Every record is assigned to exactly one bin, so the bin weights sum to 1 and
    no probability can be dropped -- including `p` exactly 0.0 or exactly 1.0.

    >>> y = np.array([0, 1, 0, 0]); p = np.array([0.0, 0.0, 0.0, 1.0])
    >>> round(ece(y, p, 10), 6)        # NB10's version returns 0.25: it drops p == 0
    0.5
    >>> round(ece(np.array([0, 1]), np.array([0.0, 1.0]), 10), 6)   # perfect
    0.0
    >>> round(ece(np.array([1, 0]), np.array([0.0, 1.0]), 10), 6)   # worst case
    1.0
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    if y_true.shape != p.shape:
        raise ValueError(f'y_true {y_true.shape} and p {p.shape} must match')
    if n_bins < 1:
        raise ValueError(f'n_bins must be >= 1, got {n_bins}')
    if p.size == 0:
        return float('nan')

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # right=True makes the bins (lower, upper]; the clip puts p == 0.0 in bin 0
    # and p == 1.0 in the last bin, so nothing falls outside.
    idx = np.clip(np.digitize(p, edges, right=True) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() / p.size * abs(y_true[m].mean() - p[m].mean())
    return float(total)


def macro_ece(y_true: np.ndarray, p: np.ndarray, n_bins: int = DEFAULT_N_BINS, *,
              group: str = '') -> ECEResult:
    """ECE averaged over classes, with the bin count recorded.

    >>> y = np.array([[0, 1], [1, 0]]); p = np.array([[0.0, 1.0], [1.0, 0.0]])
    >>> r = macro_ece(y, p, 10)
    >>> r.value, r.n_bins, r.n_classes
    (0.0, 10, 2)
    """
    y_true = np.asarray(y_true)
    p = np.asarray(p, dtype=np.float64)
    if y_true.shape != p.shape:
        raise ValueError(f'y_true {y_true.shape} and p {p.shape} must match')
    per_class = [ece(y_true[:, k], p[:, k], n_bins) for k in range(p.shape[1])]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    occupied = len(np.unique(np.clip(np.digitize(p.ravel(), edges, right=True) - 1,
                                     0, n_bins - 1)))
    return ECEResult(value=float(np.mean(per_class)), n_bins=n_bins,
                     n_records=int(p.shape[0]), n_classes=int(p.shape[1]),
                     per_class=[float(v) for v in per_class],
                     occupied_bins=int(occupied), group=group)
