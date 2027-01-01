from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit, logsumexp

from probabilistic_models_lab.experiments import small_grid
from probabilistic_models_lab.ising import grid, grid_pairs, product_agreement
from probabilistic_models_lab.variational import mean_field, product_magnetization


def test_one_sequential_sweep_and_reverse_kl():
    model = grid([[0.2, -0.4]], 0.5)
    start = np.array([-0.8, 0.6])
    fit = mean_field(model, start, max_sweeps=1)
    first = np.tanh(0.2 + 0.5 * 0.6)
    second = np.tanh(-0.4 + 0.5 * first)
    assert_allclose(fit.means, [first, second])
    assert_allclose(fit.changes, [max(first + 0.8, 0.6 - second)])
    assert_array_equal(start, [-0.8, 0.6])
    assert not fit.converged and fit.reason == "max_sweeps"

    # A separate sum over all four states checks both energy and entropy.
    states = np.array(list(product([-1, 1], repeat=2)))
    a, b = states.T
    scores = 0.2 * a - 0.4 * b + 0.5 * a * b
    log_z = logsumexp(scores)
    for bound, m in zip(fit.elbo, (start, fit.means), strict=True):
        q = np.prod((1 + states * m) / 2, axis=1)
        kl = q @ (np.log(q) - (scores - log_z))
        assert_allclose(log_z - bound, kl)


@pytest.mark.parametrize("coupling", [0, 0.25, 0.5, 0.85])
def test_grid_bounds_and_independence(coupling):
    pairs = grid_pairs((3, 3))
    for model in (small_grid(coupling), grid(np.zeros((3, 3)), coupling)):
        exact = model.exact_stats(pairs)
        for start in (-0.9, 0, 0.9):
            fit = mean_field(model, start)
            assert fit.converged and fit.reason == "tolerance"
            assert len(fit.elbo) == len(fit.changes) + 1
            assert fit.changes[-1] <= 1e-10
            assert np.all(np.diff(fit.elbo) >= -1e-12)
            assert np.all(fit.elbo <= exact.log_z + 1e-12)
            if coupling == 0:
                assert_allclose(fit.positive, expit(2 * model.fields))
                assert_allclose(fit.positive, exact.positive)
                assert_allclose(fit.elbo[-1], exact.log_z)
                assert_allclose(product_agreement(fit.means, pairs), exact.agreement)
                assert_allclose(product_magnetization(fit.means), exact.magnetization)


def test_zero_field_stationary_point_can_miss_dependence():
    model = grid(np.zeros((3, 3)), 0.85)
    pairs = grid_pairs((3, 3))
    exact = model.exact_stats(pairs)
    fit = mean_field(model, 0)
    assert_array_equal(fit.changes, [0])
    assert_allclose(fit.positive, exact.positive)
    assert product_agreement(fit.means, pairs) == 0.5 < exact.agreement
    assert fit.elbo[-1] < mean_field(model, 0.9).elbo[-1]


def test_saturated_spins_are_finite():
    model = grid([[-1000, 1000]], 0)
    with np.errstate(all="raise"):
        fit = mean_field(model, [1, -1])
        assert_array_equal(fit.positive, [0, 1])
        assert_allclose(fit.elbo, [-2000, 2000, 2000])
        assert_array_equal(product_magnetization(fit.means), [0, 1, 0])


@pytest.mark.parametrize("start", [np.nan, np.inf, 1.01, [-1.1] * 9, [0], [[0] * 9]])
def test_invalid_initial_means(start):
    with pytest.raises(ValueError):
        mean_field(small_grid(0.25), start)


@pytest.mark.parametrize(
    "options",
    [{"max_sweeps": 0}, {"max_sweeps": 1.5}, {"tolerance": 0}, {"tolerance": np.inf}],
)
def test_invalid_stopping_rule(options):
    with pytest.raises(ValueError):
        mean_field(small_grid(0.25), 0, **options)
