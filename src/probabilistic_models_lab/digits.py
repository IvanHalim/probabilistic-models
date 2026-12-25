"""Discrete naive Bayes and tree-augmented naive Bayes (TAN) for digits."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from .discrete import BayesNet, Factor

SPLIT_SEED = 31415
BINS = (1, 6, 12)


def digit_data():
    """Quantize each pixel with fixed cut points, preserving all 64 positions."""
    images, y = load_digits(return_X_y=True)
    x = np.digitize(images, BINS)
    train, rest = train_test_split(
        np.arange(len(x)), stratify=y, test_size=0.3, random_state=SPLIT_SEED
    )
    val, test = train_test_split(
        rest, stratify=y[rest], test_size=0.5, random_state=SPLIT_SEED + 1
    )
    return tuple((x[ids], y[ids]) for ids in (train, val, test))


def hide_center(x):
    """Mark the central two columns as unobserved, leaving all other pixels alone."""
    copy = x.copy().reshape(-1, 8, 8)
    copy[:, :, 3:5] = -1
    return copy.reshape(-1, 64)


def _mi(counts):
    """Empirical mutual information from one or more contingency tables."""
    p = counts / np.maximum(1, counts.sum(axis=(-1, -2), keepdims=True))
    independent = p.sum(-1, keepdims=True) * p.sum(-2, keepdims=True)
    ratio = np.divide(p, independent, out=np.ones_like(p), where=p > 0)
    return (p * np.log(ratio)).sum(axis=(-1, -2))


def _tree(x, y, k, bins):
    """Conditional mutual information, then a deterministic maximum spanning tree."""
    n, d = x.shape
    freqs = np.bincount(y, minlength=k) / n
    relevance = np.empty(d)
    weights = np.zeros((d, d))
    for i in range(d):
        idx = y * bins + x[:, i]
        relevance[i] = _mi(np.bincount(idx, minlength=k * bins).reshape(k, bins))
        for j in range(i):
            counts = np.bincount(idx * bins + x[:, j], minlength=k * bins * bins).reshape(
                k, bins, bins
            )
            weights[i, j] = weights[j, i] = freqs @ _mi(counts)
    parents = np.full(d, -1, dtype=int)
    order = [int(relevance.argmax())]
    while len(order) < d:
        candidates = weights[order].copy()
        candidates[:, order] = -np.inf
        row, child = np.unravel_index(candidates.argmax(), candidates.shape)
        parents[child] = order[row]
        order.append(int(child))
    return parents, tuple(order)


@dataclass(frozen=True)
class TreeClassifier:
    prior: np.ndarray
    parents: np.ndarray
    order: tuple[int, ...]
    tables: tuple[np.ndarray, ...]
    bins: int

    def as_network(self):
        """Expose the exact same tables to the general variable-elimination engine."""
        tables = [Factor("class", self.prior)]
        for i, parent in enumerate(self.parents):
            scope = ["class"]
            if parent >= 0:
                scope.append(f"x{parent}")
            tables.append(Factor([*scope, f"x{i}"], self.tables[i]))
        return BayesNet(tables)

    def log_joint(self, x):
        """Compute log P(class, observed pixels) by leaf-to-root sum-product.

        Missing features are -1. A missing parent can still carry information
        from its observed descendants. Release each message after consuming it.
        """
        x = np.asarray(x)
        if (
            x.ndim != 2
            or x.shape[1] != len(self.parents)
            or x.dtype.kind not in "iu"
            or np.any(x < -1)
            or np.any(x >= self.bins)
        ):
            raise ValueError("Invalid observations. Code missing values as -1")
        joint = np.broadcast_to(np.log(self.prior), (len(x), len(self.prior))).copy()
        pending = {}
        for i in reversed(self.order):
            observed = x[:, i, None]
            allowed = (observed == -1) | (observed == np.arange(self.bins))
            local = np.where(allowed[:, None, :], 0.0, -np.inf) + pending.pop(i, 0.0)
            table = np.log(self.tables[i])
            parent = self.parents[i]
            if parent < 0:
                joint += logsumexp(local + table[None, :, :], axis=-1)
            else:
                message = logsumexp(local[:, :, None, :] + table[None, :, :, :], axis=-1)
                pending[parent] = pending.get(parent, 0.0) + message
        return joint

    def predict_proba(self, x, temperature=1.0):
        return probabilities(self.log_joint(x), temperature)


def fit_classifier(x, y, bins=4, alpha=1.0, tree=False):
    """Estimate parameters with symmetric additive smoothing for each row."""
    x, y = np.asarray(x), np.asarray(y)
    if (
        x.ndim != 2
        or not x.size
        or x.dtype.kind not in "iu"
        or y.shape != (len(x),)
        or y.dtype.kind not in "iu"
        or not np.isfinite(alpha)
        or alpha <= 0
        or not isinstance(bins, int)
        or bins < 2
        or x.min() < 0
        or x.max() >= bins
    ):
        raise ValueError("Training requires complete integer data, valid bins and alpha>0")
    x, y = x.astype(int), y.astype(int)
    k = len(np.unique(y))
    if not np.array_equal(np.unique(y), np.arange(k)):
        raise ValueError("Use consecutive class labels starting at zero")
    if tree:
        parents, order = _tree(x, y, k, bins)
    else:
        parents, order = np.full(x.shape[1], -1, dtype=int), tuple(range(x.shape[1]))
    prior = np.bincount(y) + alpha
    tables = []
    for i, parent in enumerate(parents):
        if parent < 0:
            counts = np.full((k, bins), float(alpha))
            np.add.at(counts, (y, x[:, i]), 1.0)
        else:
            counts = np.full((k, bins, bins), float(alpha))
            np.add.at(counts, (y, x[:, parent], x[:, i]), 1.0)
        tables.append(counts / counts.sum(axis=-1, keepdims=True))
    return TreeClassifier(prior / prior.sum(), parents, order, tuple(tables), bins)


def probabilities(scores, temperature=1.0):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    z = np.asarray(scores) / temperature
    return np.exp(z - logsumexp(z, axis=1, keepdims=True))


def fit_temperature(scores, labels):
    """Minimize validation negative log likelihood over one positive scale."""

    def loss(temp):
        z = scores / temp
        return (logsumexp(z, axis=1) - z[np.arange(len(labels)), labels]).mean()

    return float(minimize_scalar(loss, bounds=(0.2, 10.0), method="bounded").x)


def metrics(p, y):
    targets = np.eye(p.shape[1])[y]
    return {
        "accuracy": float((p.argmax(1) == y).mean()),
        "log_loss": float(-np.log(p[np.arange(len(y)), y].clip(1e-300)).mean()),
        "brier": float(np.square(p - targets).sum(axis=1).mean()),
    }
