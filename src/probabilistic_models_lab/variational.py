"""Coordinate ascent for a product of independent ±1 spin distributions."""

from dataclasses import dataclass

import numpy as np
from scipy.special import entr

from .ising import Ising


@dataclass(frozen=True)
class MeanField:
    """The ELBO trace includes initialization. Changes start with sweep one."""

    means: np.ndarray
    elbo: np.ndarray
    changes: np.ndarray
    converged: bool

    @property
    def positive(self):
        return (1 + self.means) / 2

    @property
    def reason(self):
        return "tolerance" if self.converged else "max_sweeps"


def _check_means(means):
    if means.ndim != 1 or not means.size or not (abs(means) <= 1).all():
        raise ValueError("Use a nonempty vector of spin means in [-1, 1]")


def product_magnetization(means):
    """P(M = 2k/n - 1) for k = 0,...,n positive spins under the product law."""
    means = np.asarray(means, dtype=float)
    _check_means(means)
    # An independent spin increments the count by either zero or one.
    mass = np.array([1.0])
    for m in means:
        mass = np.convolve(mass, [(1 - m) / 2, (1 + m) / 2])
    return mass


def _elbo(model, means):
    # entr(p) = -p log(p), including the continuous limit of zero at p = 0.
    entropy = (entr((1 + means) / 2) + entr((1 - means) / 2)).sum()
    return model.fields @ means + 0.5 * means @ model.J @ means + entropy


def mean_field(model: Ising, initial, tolerance=1e-10, max_sweeps=500) -> MeanField:
    """Maximize the ELBO one spin at a time, visiting sites in index order.

    Supply a common starting mean or one value per spin. Stop when the
    largest absolute change in a sweep is at most tolerance, or at the limit.
    """
    if not 0 < tolerance < np.inf:
        raise ValueError("Use a finite positive tolerance")
    if not isinstance(max_sweeps, (int, np.integer)) or max_sweeps < 1:
        raise ValueError("Use a positive integer sweep limit")
    means = np.array(initial, dtype=float, copy=True)
    if means.ndim == 0:
        means = np.full_like(model.fields, means)
    _check_means(means)
    if means.shape != model.fields.shape:
        raise ValueError("Supply one initial mean per spin")

    bounds = [_elbo(model, means)]
    changes = []
    for _ in range(max_sweeps):
        previous = means.copy()
        for i, field in enumerate(model.fields):
            # The diagonal is zero. Later sites see the new means immediately.
            means[i] = np.tanh(field + model.J[i] @ means)
        bounds.append(_elbo(model, means))
        changes.append(float(np.max(abs(means - previous))))
        if changes[-1] <= tolerance:
            break
    return MeanField(means, np.array(bounds), np.array(changes), changes[-1] <= tolerance)
