"""Finite hidden Markov models with log-domain inference and Baum–Welch learning."""

from dataclasses import dataclass

import numpy as np


def _stochastic(values, shape, name):
    x = np.array(values, dtype=float, copy=True)
    if x.shape != shape or not x.size or np.any(x < 0) or not np.isfinite(x).all():
        raise ValueError(f"Invalid {name} dimensions or probabilities")
    if not np.allclose(x.sum(-1), 1, atol=1e-10, rtol=0):
        raise ValueError(f"{name} rows must sum to one")
    x.setflags(write=False)
    return x


def _log(a):
    with np.errstate(divide="ignore"):
        return np.log(a)


def _logsum(a, axis=None):
    # logaddexp works on small arrays without ever exponentiating large scores.
    return np.logaddexp.reduce(a, axis=axis)


@dataclass(frozen=True)
class Messages:
    filtered: np.ndarray
    smoothed: np.ndarray
    pairs: np.ndarray
    log_scores: np.ndarray

    @property
    def log_likelihood(self):
        return float(self.log_scores.sum())


def _inputs(initial, transition, log_evidence):
    ell = np.asarray(log_evidence, dtype=float)
    if ell.ndim != 2 or not ell.size or np.isnan(ell).any() or np.isposinf(ell).any():
        raise ValueError("Expected nonempty T by K log observation weights")
    k = ell.shape[1]
    log_pi = _log(_stochastic(initial, (k,), "initial"))
    log_a = _log(_stochastic(transition, (k, k), "transition"))
    return log_pi, log_a, ell


def forward_backward(initial, transition, log_evidence) -> Messages:
    """One log weight per time and state. An all-zero row means a missing reading."""
    log_pi, log_a, ell = _inputs(initial, transition, log_evidence)
    n, k = ell.shape
    alpha = np.empty_like(ell)
    beta = np.zeros_like(ell)
    scores = np.empty(n)
    for t in range(n):
        pred = log_pi if t == 0 else _logsum(alpha[t - 1, :, None] + log_a, axis=0)
        joint = pred + ell[t]
        scores[t] = _logsum(joint)
        if not np.isfinite(scores[t]):
            raise ValueError(f"Impossible observation at time {t}")
        alpha[t] = joint - scores[t]
    for t in range(n - 2, -1, -1):
        future = ell[t + 1] + beta[t + 1]
        beta[t] = _logsum(log_a + future[None, :], axis=1) - scores[t + 1]
    gamma = alpha + beta
    gamma -= _logsum(gamma, axis=1)[:, None]
    xi = alpha[:-1, :, None] + log_a[None, :, :] + (ell[1:] + beta[1:])[:, None, :]
    if n > 1:
        xi -= _logsum(xi, axis=(1, 2))[:, None, None]
    return Messages(np.exp(alpha), np.exp(gamma), np.exp(xi), scores)


def viterbi(initial, transition, log_evidence):
    """Most probable complete path and its joint log probability with the evidence."""
    log_pi, log_a, ell = _inputs(initial, transition, log_evidence)
    n, k = ell.shape
    best = log_pi + ell[0]
    back = np.zeros((n, k), dtype=int)
    for t in range(1, n):
        paths = best[:, None] + log_a
        back[t] = paths.argmax(0)
        best = paths.max(0) + ell[t]
    if not np.isfinite(best.max()):
        raise ValueError("No path supports this evidence")
    path = np.empty(n, dtype=int)
    path[-1] = best.argmax()
    for t in range(n - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path, float(best.max())


@dataclass(frozen=True)
class CategoricalHMM:
    initial: np.ndarray
    transition: np.ndarray
    emission: np.ndarray

    def __post_init__(self):
        k = np.size(self.initial)
        shape = np.shape(self.emission)
        if len(shape) != 2:
            raise ValueError("Emissions must be a K by M table")
        for key, size in [
            ("initial", (k,)),
            ("transition", (k, k)),
            ("emission", (k, shape[1])),
        ]:
            object.__setattr__(self, key, _stochastic(getattr(self, key), size, key))

    def evidence(self, observations):
        obs = np.asarray(observations)
        if obs.ndim != 1 or not obs.size or obs.dtype.kind not in "iu":
            raise ValueError("Expected a nonempty integer observation sequence")
        if np.any(obs < -1) or np.any(obs >= self.emission.shape[1]):
            raise ValueError("Invalid symbol. Use -1 for a missing observation")
        out = np.zeros((len(obs), len(self.initial)))
        seen = obs != -1
        out[seen] = _log(self.emission[:, obs[seen]].T)
        return out

    def infer(self, observations):
        return forward_backward(self.initial, self.transition, self.evidence(observations))

    def decode(self, observations):
        return viterbi(self.initial, self.transition, self.evidence(observations))

    def sample(self, length, rng):
        if length < 1:
            raise ValueError("length must be positive")
        states = np.empty(length, dtype=int)
        obs = np.empty_like(states)
        for t in range(length):
            p = self.initial if t == 0 else self.transition[states[t - 1]]
            states[t] = rng.choice(len(p), p=p)
            obs[t] = rng.choice(self.emission.shape[1], p=self.emission[states[t]])
        return states, obs

    @classmethod
    def random(cls, states, symbols, rng):
        return cls(
            rng.dirichlet(np.ones(states)),
            rng.dirichlet(np.ones(states), size=states),
            rng.dirichlet(np.ones(symbols), size=states),
        )


def _rows(counts, old):
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=old.copy(), where=totals > 0)


def baum_welch(model: CategoricalHMM, sequences, max_iter=50, tol=1e-6):
    """Maximum-likelihood EM, keeping independent sequence boundaries intact.

    Returns the fitted model and likelihoods including initialization and the
    returned iterate. Missing symbols contribute no emission counts.
    """
    data = [np.asarray(x) for x in sequences]
    if not data or max_iter < 1 or tol < 0:
        raise ValueError("Supply sequences, positive iterations and nonnegative tolerance")
    history = []
    for iteration in range(max_iter + 1):
        start = np.zeros_like(model.initial)
        transitions = np.zeros_like(model.transition)
        emissions = np.zeros_like(model.emission)
        likelihood = 0.0
        for obs in data:
            result = model.infer(obs)
            likelihood += result.log_likelihood
            start += result.smoothed[0]
            transitions += result.pairs.sum(0)
            visible = obs >= 0
            np.add.at(emissions.T, obs[visible], result.smoothed[visible])
        history.append(likelihood)
        if iteration == max_iter or (
            iteration and history[-1] - history[-2] <= tol * (1 + abs(history[-2]))
        ):
            break
        model = CategoricalHMM(
            start / start.sum(),
            _rows(transitions, model.transition),
            _rows(emissions, model.emission),
        )
    return model, np.array(history)


def latency_hmm():
    """Two hidden service modes emitting fast, moderate or slow latency buckets."""
    return CategoricalHMM(
        [0.85, 0.15], [[0.95, 0.05], [0.14, 0.86]], [[0.76, 0.20, 0.04], [0.08, 0.27, 0.65]]
    )
