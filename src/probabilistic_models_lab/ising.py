"""A binary Markov random field with exact, message-passing and sampling solvers."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import expit, logsumexp

from .discrete import Factor


@dataclass(frozen=True)
class Beliefs:
    positive: np.ndarray
    residuals: np.ndarray
    converged: bool


@dataclass(frozen=True)
class ExactStats:
    """Entry k of magnetization is P(mean spin = 2k/n - 1)."""

    log_z: float
    positive: np.ndarray
    agreement: float
    magnetization: np.ndarray


@dataclass(frozen=True)
class Ising:
    """p(s) proportional to exp(h @ s + s @ J @ s / 2), s_i in {-1, 1}."""

    fields: np.ndarray
    J: np.ndarray

    def __post_init__(self):
        h = np.asarray(self.fields, dtype=float)
        j = np.asarray(self.J, dtype=float)
        if h.ndim != 1 or not h.size or j.shape != (h.size, h.size):
            raise ValueError("Expected fields of length n and an n by n interaction matrix")
        if not np.isfinite(h).all() or not np.isfinite(j).all():
            raise ValueError("Fields and interactions must be finite")
        if np.any(j.diagonal()) or not np.array_equal(j, j.T):
            raise ValueError("Interactions must be symmetric with a zero diagonal")
        object.__setattr__(self, "fields", h.copy())
        object.__setattr__(self, "J", j.copy())

    def factors(self):
        spins = np.array([-1.0, 1.0])
        unary = [Factor(f"s{i}", h * spins, log=True) for i, h in enumerate(self.fields)]
        edges = np.argwhere(np.triu(self.J, 1) != 0)
        pairs = [
            Factor((f"s{i}", f"s{j}"), self.J[i, j] * np.outer(spins, spins), log=True)
            for i, j in edges
        ]
        return unary + pairs

    def _enumerate(self):
        n = len(self.fields)
        if n > 16:
            raise ValueError("Exact enumeration is limited to 16 spins")
        states = np.array(list(product((-1.0, 1.0), repeat=n)))
        scores = states @ self.fields + 0.5 * ((states @ self.J) * states).sum(1)
        log_z = float(logsumexp(scores))
        return states, np.exp(scores - log_z), log_z

    def exact(self):
        """Enumerate all configurations of a tiny model as an independent reference."""
        states, p, _ = self._enumerate()
        return p @ (states > 0)

    def exact_stats(self, pairs):
        """Summarize the joint distribution, including pairs whose coupling is zero."""
        states, p, log_z = self._enumerate()
        positive = states > 0
        return ExactStats(
            log_z,
            p @ positive,
            float(p @ agreement(states, pairs)),
            np.bincount(positive.sum(axis=1), weights=p),
        )

    def propagate(self, damping=0.0, tolerance=1e-10, max_steps=250):
        """Synchronous sum-product. Messages store half the log odds.

        Damping retains a fraction of the old log message. Stop using the raw
        fixed-point residual, so heavy damping alone cannot imply convergence.
        """
        if not 0 <= damping < 1 or not tolerance > 0 or max_steps < 1:
            raise ValueError("Check damping, tolerance and max_steps")
        src, dst = np.nonzero(self.J)
        weight = self.J[src, dst]
        messages = np.zeros_like(self.J)
        residuals = []
        for _ in range(max_steps):
            incoming = self.fields + messages.sum(0)
            cavity = incoming[src] - messages[dst, src]
            a, b = cavity + weight, cavity - weight
            update = 0.5 * (np.logaddexp(a, -a) - np.logaddexp(b, -b))
            delta = update - messages[src, dst]
            residuals.append(float(np.max(abs(delta), initial=0.0)))
            messages[src, dst] += (1 - damping) * delta
            if residuals[-1] <= tolerance:
                break
        positive = expit(2 * (self.fields + messages.sum(0)))
        return Beliefs(positive, np.array(residuals), residuals[-1] <= tolerance)

    def _gibbs_sweep(self, state, rng):
        """Update one state or a batch in place, reusing each new spin immediately."""
        order = rng.permutation(len(self.fields))
        uniforms = rng.random((len(order), *state.shape[:-1]))
        for i, u in zip(order, uniforms, strict=True):
            p = expit(2 * (self.fields[i] + state @ self.J[i]))
            state[..., i] = 2 * (u < p) - 1

    def gibbs(self, draws, burn, rng, chains=4, initial=None):
        """One random-permutation sweep per draw, vectorized across chains."""
        if min(draws, chains) < 1 or burn < 0:
            raise ValueError("Use positive chains and draws and nonnegative burn-in")
        n = len(self.fields)
        if initial is None:
            state = rng.choice([-1, 1], size=(chains, n))
        else:
            state = np.asarray(initial).copy()
            if state.shape != (chains, n) or not np.isin(state, [-1, 1]).all():
                raise ValueError("Initial spins must be ±1 with shape (chains, nodes)")
        state = state.astype(np.int8)
        samples = np.empty((chains, draws, n), dtype=np.int8)
        for sweep in range(draws + burn):
            self._gibbs_sweep(state, rng)
            if sweep >= burn:
                samples[:, sweep - burn] = state
        return samples


def grid_pairs(shape):
    """Horizontal and vertical neighbors by row-major index, independent of coupling."""
    rows, cols = shape
    if min(rows, cols) < 1:
        raise ValueError("Expected a nonempty rectangular grid")
    ids = np.arange(rows * cols).reshape(shape)
    vertical = np.column_stack((ids[:-1, :].ravel(), ids[1:, :].ravel()))
    horizontal = np.column_stack((ids[:, :-1].ravel(), ids[:, 1:].ravel()))
    return np.concatenate((vertical, horizontal))


def _pair_indices(pairs, n):
    pairs = np.asarray(pairs)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or not pairs.size
        or not np.issubdtype(pairs.dtype, np.integer)
        or pairs.min() < 0
        or pairs.max() >= n
        or np.any(pairs[:, 0] == pairs[:, 1])
    ):
        raise ValueError("Expected one or more pairs of distinct node indices")
    return pairs.T


def agreement(samples, pairs):
    """Fraction of pairs agreeing in each draw, with spins on the last axis."""
    samples = np.asarray(samples)
    i, j = _pair_indices(pairs, samples.shape[-1])
    return (samples[..., i] == samples[..., j]).mean(axis=-1)


def product_agreement(means, pairs):
    """Expected agreement under independent spins with the given means."""
    means = np.asarray(means, dtype=float)
    if means.ndim != 1 or not np.all(abs(means) <= 1):
        raise ValueError("Expected one mean in [-1, 1] per spin")
    i, j = _pair_indices(pairs, len(means))
    return float((1 + (means[i] * means[j]).mean()) / 2)


def grid(fields, coupling):
    """Connect horizontal and vertical neighbors. No wraparound at the edges."""
    fields = np.asarray(fields, dtype=float)
    if fields.ndim != 2 or not fields.size:
        raise ValueError("Expected a nonempty rectangular field")
    i, j = grid_pairs(fields.shape).T
    J = np.zeros((fields.size, fields.size))
    J[i, j] = coupling
    return Ising(fields.ravel(), J + J.T)


def noisy_grid(observations, flip, coupling):
    """Posterior for observed ±1 pixels with independent sign flips."""
    obs = np.asarray(observations)
    if not np.isin(obs, [-1, 1]).all() or not 0 < flip < 1:
        raise ValueError("Use ±1 observations and a flip probability in (0, 1)")
    return grid(0.5 * np.log((1 - flip) / flip) * obs, coupling)


def split_rhat(samples):
    """Classical split R-hat, for a scalar statistic in each of several chains.

    This elementary diagnostic reports infinity for zero within-chain variation.
    It is deliberately conservative and does not use rank normalization.
    """
    x = np.asarray(samples, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 4 or not np.isfinite(x).all():
        raise ValueError("Need finite samples from at least two chains of length four")
    half = x.shape[1] // 2
    z = np.concatenate((x[:, :half], x[:, -half:]))
    within = z.var(1, ddof=1).mean()
    if within == 0:
        return float("inf")
    between = half * z.mean(1).var(ddof=1)
    return float(np.sqrt(((half - 1) * within + between) / (half * within)))
