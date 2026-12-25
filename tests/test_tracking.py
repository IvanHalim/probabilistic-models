import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import multivariate_normal

from probabilistic_models_lab.kalman import kalman, tracking_example
from probabilistic_models_lab.particles import bootstrap, systematic, track


def test_smoothing_matches_batch_gaussian_conditioning():
    # Prior x[t] = x[0] + a sum of t independent Gaussian increments.
    y = np.array([1.0, np.nan, 0.4, -0.2])
    times = np.arange(len(y))
    K = 2 + 0.3 * np.minimum.outer(times, times)
    obs = times[np.isfinite(y)]
    cross = K[:, obs]
    V = K[np.ix_(obs, obs)] + 0.5 * np.eye(len(obs))
    mean = 0.1 + cross @ np.linalg.solve(V, y[obs] - 0.1)
    cov = K - cross @ np.linalg.solve(V, cross.T)
    out = kalman(y, [0.1], [[2]], [[1]], [[0.3]], [[1]], [[0.5]])
    assert_allclose(out.smoothed[:, 0], mean)
    assert_allclose(out.smoothed_cov[:, 0, 0], cov.diagonal())
    assert out.log_scores[1] == 0
    assert_allclose(
        out.log_scores.sum(),
        multivariate_normal.logpdf(y[obs], mean=np.full(len(obs), 0.1), cov=V),
    )


def test_partial_measurement_drops_only_missing_channels():
    h = np.array([[1.0], [2.0]])
    joint = kalman([[np.nan, 1.5]], [0], [[1]], [[1]], [[0]], h, [[2, 0.1], [0.1, 1]])
    reduced = kalman([1.5], [0], [[1]], [[1]], [[0]], h[1:], [[1]])
    assert_allclose(joint.filtered, reduced.filtered)
    assert_allclose(joint.filtered_cov, reduced.filtered_cov)
    assert_allclose(joint.log_scores, reduced.log_scores)


def test_future_data_changes_only_smoother_in_prefix():
    _, y, params = tracking_example()
    out = kalman(y, **params)
    other = y.copy()
    other[30:] += 10
    changed = kalman(other, **params)
    assert_allclose(out.filtered[:30], changed.filtered[:30])
    assert not np.allclose(out.smoothed[:30], changed.smoothed[:30])
    assert_allclose(out.filtered[np.isnan(y)], out.predicted[np.isnan(y)])
    assert_allclose(out.filtered[-1], out.smoothed[-1])
    assert np.linalg.eigvalsh(out.smoothed_cov).min() > 0
    assert np.linalg.eigvalsh(out.filtered_cov - out.smoothed_cov).min() > -1e-10


@pytest.mark.parametrize("key,bad", [("Q", np.diag([-1, 0])), ("R", [[0]]), ("H", [[1, 0, 1]])])
def test_invalid_model(key, bad):
    _, y, params = tracking_example()
    params[key] = bad
    with pytest.raises(ValueError):
        kalman(y, **params)


def test_systematic_resampling():
    rng = np.random.default_rng(11)
    assert_array_equal(systematic([0.25] * 4, rng), np.arange(4))
    assert_array_equal(systematic([0, 0, 1, 0], rng), np.full(4, 2))
    assert_array_equal(systematic([0.5, 0, 0.25, 0.25], rng), [0, 0, 2, 3])
    with pytest.raises(ValueError):
        systematic([0.7, 0.7], rng)


def stationary(x, rng):
    return x


def likelihood(y, x):
    return np.log([0.2, 0.8])


def test_sequential_weights_accumulate_and_missing_reading_is_neutral():
    out = bootstrap(
        [1, np.nan, 1],
        [[0], [1]],
        stationary,
        likelihood,
        np.random.default_rng(9),
        threshold=0,
    )
    assert_allclose(out.weights, [[0.2, 0.8], [0.2, 0.8], [1 / 17, 16 / 17]])
    assert_allclose(out.means[:, 0], out.weights[:, 1])
    assert_allclose(out.covariances[:, 0, 0], out.weights.prod(axis=1))
    assert_allclose(out.ess, 1 / (out.weights**2).sum(1))
    assert_allclose(np.exp(out.log_scores), [0.5, 1, 0.68])
    assert not out.resampled.any()


def test_weights_are_reset_only_after_summaries():
    out = bootstrap(
        [1, np.nan],
        [[0], [1]],
        stationary,
        likelihood,
        np.random.default_rng(5),
        threshold=0.95,
    )
    assert_array_equal(out.resampled, [True, False])
    assert_allclose(out.weights, [[0.2, 0.8], [0.5, 0.5]])


def test_zero_mass_does_not_silently_reset_particles():
    with pytest.raises(ValueError, match="collapsed"):
        bootstrap(
            [1],
            [[1], [2]],
            stationary,
            lambda y, x: np.full(2, -np.inf),
            np.random.default_rng(1),
        )


def test_particle_filter_tracks_kalman_and_repeats():
    _, y, params = tracking_example()
    reference = kalman(y, **params).filtered[:, 0]
    out = track(y, params, 2048, seed=19)
    assert np.sqrt(np.mean((reference - out.means[:, 0]) ** 2)) < 0.2
    assert_allclose(out.weights.sum(1), 1)
    assert_allclose(out.means, track(y, params, 2048, seed=19).means)
