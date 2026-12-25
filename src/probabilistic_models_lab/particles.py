"""Bootstrap particle filtering with adaptive systematic resampling."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


def systematic(weights, rng):
    """One random offset, then N equally spaced points on the weighted CDF."""
    weights = np.asarray(weights, dtype=float)
    if (
        weights.ndim != 1
        or not weights.size
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1)
    ):
        raise ValueError("Expected a probability vector")
    cdf = np.cumsum(weights / weights.sum())
    cdf[-1] = 1.0
    points = (rng.random() + np.arange(len(weights))) / len(weights)
    return np.searchsorted(cdf, points, side="right")


@dataclass(frozen=True)
class ParticlePath:
    means: np.ndarray
    covariances: np.ndarray
    ess: np.ndarray
    resampled: np.ndarray
    log_scores: np.ndarray
    particles: np.ndarray
    weights: np.ndarray


def bootstrap(observations, initial, transition, log_likelihood, rng, threshold=0.5):
    """Run a bootstrap filter on a scalar observation stream with NaN dropouts.

    initial is an (N,d) sample from the time-zero prior. transition(x,rng)
    returns an array of that shape. log_likelihood(y,x) returns N log scores.
    Stored summaries and particles precede resampling for the following step.
    """
    y = np.asarray(observations, dtype=float)
    x = np.array(initial, dtype=float, copy=True)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected an initial cloud with shape (N,d)")
    if y.ndim != 1 or not y.size or np.isinf(y).any() or not 0 <= threshold <= 1:
        raise ValueError("Check observation series and resampling threshold")
    n, d = x.shape
    log_w = np.full(n, -np.log(n))
    clouds = np.empty((len(y), n, d))
    weights = np.empty((len(y), n))
    means = np.empty((len(y), d))
    covs = np.empty((len(y), d, d))
    scores = np.zeros(len(y))
    ess = np.empty(len(y))
    resampled = np.zeros(len(y), dtype=bool)
    for t, obs in enumerate(y):
        if t:
            x = np.asarray(transition(x, rng), dtype=float)
            if x.shape != (n, d) or not np.isfinite(x).all():
                raise ValueError("Transition must produce a finite cloud of the original shape")
        if not np.isnan(obs):
            ll = np.asarray(log_likelihood(obs, x), dtype=float)
            if ll.shape != (n,):
                raise ValueError("Each particle needs one log likelihood")
            log_w = log_w + ll
            scores[t] = logsumexp(log_w)
            if not np.isfinite(scores[t]):
                raise ValueError(f"Particle weights collapsed at time {t}")
            log_w -= scores[t]
        w = np.exp(log_w)
        clouds[t], weights[t] = x, w
        means[t] = w @ x
        centered = x - means[t]
        covs[t] = (centered.T * w) @ centered
        ess[t] = 1.0 / (w @ w)
        if t + 1 < len(y) and ess[t] < threshold * n:
            x = x[systematic(w, rng)]
            log_w.fill(-np.log(n))
            resampled[t] = True
    return ParticlePath(means, covs, ess, resampled, scores, clouds, weights)


def normal_logpdf(value, mean, sd):
    if not sd > 0:
        raise ValueError("Positive standard deviation required")
    return -0.5 * ((value - mean) / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi)


def track(y, params, count, seed, threshold=0.5):
    """Use the same linear model as the exact Kalman reference, one sensor."""
    if count < 1 or np.shape(params["H"])[0] != 1:
        raise ValueError("Expected a positive particle count and one observation channel")
    rng = np.random.default_rng(seed)
    init = rng.multivariate_normal(params["initial_mean"], params["initial_cov"], size=count)

    def move(x, rng):
        noise = rng.multivariate_normal(np.zeros(x.shape[1]), params["Q"], size=len(x))
        return x @ params["F"].T + noise

    def score(obs, x):
        return normal_logpdf(obs, x @ params["H"][0], np.sqrt(params["R"][0, 0]))

    return bootstrap(y, init, move, score, rng, threshold)
