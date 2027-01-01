"""Independent Ising chains and diagnostics for scalar functions of their draws."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import correlate

from .ising import split_rhat


@dataclass(frozen=True)
class Chains:
    samples: np.ndarray
    proposed: np.ndarray
    accepted: np.ndarray

    @property
    def acceptance_rate(self):
        total = self.proposed.sum()
        return float(self.accepted.sum() / total) if total else None


def flip_log_acceptance(model, state):
    """Log Metropolis acceptance probability for proposing s -> -s.

    The reverse move has the same proposal probability. Every product s_i s_j
    stays fixed, while the field term changes from h @ s to -(h @ s).
    """
    return min(0.0, -2.0 * float(model.fields @ state))


def sample_chains(model, draws, burn, seed, initial, flip_probability=0.0):
    """Run one local sweep then an optional global proposal per iteration.

    Each row of initial starts a chain with independent site orders and uniforms.
    Reusing the seed across methods pairs the local randomness, since the flip
    step has its own stream. Proposal and acceptance counts include warm-up.
    """
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Use a positive integer number of draws")
    if not isinstance(burn, (int, np.integer)) or burn < 0:
        raise ValueError("Use a nonnegative integer burn-in")
    if not 0 <= flip_probability <= 1:
        raise ValueError("Flip probability must be in [0, 1]")
    starts = np.asarray(initial)
    if (
        starts.ndim != 2
        or not len(starts)
        or starts.shape[1] != len(model.fields)
        or not np.isin(starts, [-1, 1]).all()
    ):
        raise ValueError("Initial spins must be ±1 with shape (chains, nodes)")

    samples = np.empty((len(starts), draws, starts.shape[1]), dtype=np.int8)
    proposed = np.zeros(len(starts), dtype=int)
    accepted = np.zeros_like(proposed)
    for c, stream in enumerate(np.random.SeedSequence(seed).spawn(len(starts))):
        local, flip = map(np.random.default_rng, stream.spawn(2))
        state = starts[c].astype(np.int8)
        for sweep in range(burn + draws):
            model._gibbs_sweep(state, local)
            if flip_probability and flip.random() < flip_probability:
                proposed[c] += 1
                # 1 - U is uniform on (0, 1], so its log is always finite.
                if np.log1p(-flip.random()) <= flip_log_acceptance(model, state):
                    state *= -1
                    accepted[c] += 1
            if sweep >= burn:
                samples[c, sweep - burn] = state
    return Chains(samples, proposed, accepted)


def mode_switches(magnetization):
    """Count sign changes per retained chain, skipping exact ties at zero."""
    traces = np.asarray(magnetization)
    if traces.ndim != 2 or not np.isfinite(traces).all():
        raise ValueError("Expected finite magnetizations with shape (chains, draws)")
    signs = [np.sign(row[row != 0]) for row in traces]
    return np.array([np.count_nonzero(np.diff(row)) for row in signs], dtype=int)


def diagnostics(traces):
    """Classical split R-hat and an initial positive sequence MCMC ESS.

    Both are unavailable for fewer than two chains or four draws per chain,
    or no within-split variation. Drop the middle draw of odd-length chains.
    ESS estimates the number of independent draws for this scalar's mean.
    It measures serial dependence, unlike the particle filter's weight ESS.
    """
    x = np.asarray(traces, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite traces with shape (chains, draws)")
    if x.shape[0] < 2 or x.shape[1] < 4:
        return None, None
    n = x.shape[1] // 2
    z = np.concatenate((x[:, :n], x[:, -n:]))
    if (z == z[:, :1]).all():
        return None, None

    rhat = split_rhat(x)
    within = z.var(axis=1, ddof=1).mean()
    variance = within * rhat**2  # Includes differences between split-chain means.
    centered = z - z.mean(axis=1, keepdims=True)
    # At lag t, sum the n-t overlapping products and divide by n.
    sums = [correlate(row, row, mode="full")[n - 1 :] for row in centered]
    autocov = np.mean(sums, axis=0) / n
    rho = 1 - (within - autocov) / variance
    rho[0] = 1.0

    # Sum adjacent pairs (0, 1), (2, 3), ... until the first nonpositive pair.
    pairs = rho[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    stop = np.flatnonzero(pairs <= 0)
    if stop.size:
        pairs = pairs[: stop[0]]
    tau = max(1.0, 2 * pairs.sum() - 1)  # Cap ESS at the number of draws used.
    return rhat, float(z.size / tau)
