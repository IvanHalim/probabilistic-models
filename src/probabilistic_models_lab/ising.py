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

    def exact(self):
        """Enumerate all configurations of a tiny model as an independent reference."""
        n = len(self.fields)
        if n > 16:
            raise ValueError("Exact enumeration is limited to 16 spins")
        states = np.array(list(product((-1.0, 1.0), repeat=n)))
        scores = states @ self.fields + 0.5 * ((states @ self.J) * states).sum(1)
        p = np.exp(scores - logsumexp(scores))
        return p @ (states > 0)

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
            for i in rng.permutation(n):
                p = expit(2 * (self.fields[i] + state @ self.J[i]))
                state[:, i] = np.where(rng.random(chains) < p, 1, -1)
            if sweep >= burn:
                samples[:, sweep - burn] = state
        return samples


def grid(fields, coupling):
    """Connect horizontal and vertical neighbors. No wraparound at the edges."""
    fields = np.asarray(fields, dtype=float)
    if fields.ndim != 2 or not fields.size:
        raise ValueError("Expected a nonempty rectangular field")
    ids = np.arange(fields.size).reshape(fields.shape)
    J = np.zeros((fields.size, fields.size))
    J[ids[:-1, :], ids[1:, :]] = coupling
    J[ids[:, :-1], ids[:, 1:]] = coupling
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
