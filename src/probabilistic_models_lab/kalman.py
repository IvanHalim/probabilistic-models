"""Linear Gaussian state estimation using solves and Joseph covariance updates."""

from dataclasses import dataclass

import numpy as np


def _sym(a):
    return (a + a.T) / 2


def _cov(a, n, name, positive=False):
    x = np.asarray(a, dtype=float)
    if (
        x.shape != (n, n)
        or not np.isfinite(x).all()
        or not np.allclose(x, x.T)
        or np.linalg.eigvalsh(x).min() < -1e-10
    ):
        raise ValueError(f"{name} must be a symmetric positive semidefinite covariance")
    if positive and np.linalg.eigvalsh(x).min() <= 0:
        raise ValueError(f"{name} must be positive definite")
    return _sym(x)


@dataclass(frozen=True)
class GaussianPath:
    predicted: np.ndarray
    predicted_cov: np.ndarray
    filtered: np.ndarray
    filtered_cov: np.ndarray
    smoothed: np.ndarray
    smoothed_cov: np.ndarray
    log_scores: np.ndarray


def kalman(observations, initial_mean, initial_cov, F, Q, H, R):
    """Kalman filter and Rauch–Tung–Striebel smoother.

    The initial distribution is at t=0 before y[0]. Use NaN for any missing
    observation component. Predicted covariances must be nonsingular.
    """
    y = np.asarray(observations, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    mean = np.asarray(initial_mean, dtype=float)
    F, H = np.asarray(F, dtype=float), np.asarray(H, dtype=float)
    if y.ndim != 2 or not y.size or np.isinf(y).any() or mean.ndim != 1 or not mean.size:
        raise ValueError("Expected observations (T, m) and an initial vector")
    tmax, m = y.shape
    n = len(mean)
    if (
        F.shape != (n, n)
        or H.shape != (m, n)
        or not all(np.isfinite(a).all() for a in (F, H, mean))
    ):
        raise ValueError("Check model matrix dimensions and values")
    P = _cov(initial_cov, n, "initial_cov", True)
    Q, R = _cov(Q, n, "Q"), _cov(R, m, "R", True)
    pred, filtered = np.empty((2, tmax, n))
    pp, pf = np.empty((2, tmax, n, n))
    log_scores = np.zeros(tmax)
    for t, row in enumerate(y):
        if t:
            mean = F @ mean
            P = _sym(F @ P @ F.T + Q)
        pred[t], pp[t] = mean, P
        keep = ~np.isnan(row)
        if np.any(keep):
            h, r = H[keep], R[np.ix_(keep, keep)]
            residual = row[keep] - h @ mean
            S = h @ P @ h.T + r
            gain = np.linalg.solve(S, h @ P).T
            mean = mean + gain @ residual
            A = np.eye(n) - gain @ h
            P = _sym(A @ P @ A.T + gain @ r @ gain.T)
            log_scores[t] = -0.5 * (
                len(residual) * np.log(2 * np.pi)
                + np.linalg.slogdet(S)[1]
                + residual @ np.linalg.solve(S, residual)
            )
        filtered[t], pf[t] = mean, P
    smooth, ps = filtered.copy(), pf.copy()
    for t in range(tmax - 2, -1, -1):
        gain = np.linalg.solve(pp[t + 1], F @ pf[t]).T
        smooth[t] += gain @ (smooth[t + 1] - pred[t + 1])
        ps[t] = _sym(pf[t] + gain @ (ps[t + 1] - pp[t + 1]) @ gain.T)
    return GaussianPath(pred, pp, filtered, pf, smooth, ps, log_scores)


def tracking_example(seed=7, length=60):
    """Simulate position, velocity and a noisy position sensor with a dropout."""
    if length < 2:
        raise ValueError("Need at least two time steps")
    rng = np.random.default_rng(seed)
    params = dict(
        initial_mean=np.array([0.0, 0.4]),
        initial_cov=np.diag([1.0, 0.09]),
        F=np.array([[1.0, 1.0], [0.0, 1.0]]),
        Q=np.diag([0.04, 0.03]),
        H=np.array([[1.0, 0.0]]),
        R=np.array([[1.44]]),
    )
    x = np.empty((length, 2))
    x[0] = rng.multivariate_normal(params["initial_mean"], params["initial_cov"])
    for t in range(1, length):
        x[t] = params["F"] @ x[t - 1] + rng.multivariate_normal([0, 0], params["Q"])
    y = x[:, 0] + rng.normal(0, 1.2, length)
    y[length // 3 : length // 3 + max(1, length // 8)] = np.nan
    return x, y, params
