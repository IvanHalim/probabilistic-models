from math import comb

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import expit

from probabilistic_models_lab.discrete import eliminate
from probabilistic_models_lab.experiments import small_grid
from probabilistic_models_lab.ising import agreement, grid, grid_pairs, product_agreement

PAIRS = grid_pairs((3, 3))


@pytest.mark.parametrize("coupling", [0, 0.25, 0.50, 0.85])
@pytest.mark.parametrize("zero_fields", [True, False])
def test_exact_joint_summaries_against_elimination(coupling, zero_fields):
    model = grid(np.zeros((3, 3)), coupling) if zero_fields else small_grid(coupling)
    stats = model.exact_stats(PAIRS)
    factors = model.factors()
    matches = []
    for i, j in PAIRS:
        result = eliminate(factors, (f"s{i}", f"s{j}"))
        table = result.posterior.values
        assert_allclose(result.log_mass, stats.log_z, atol=1e-12)
        assert_allclose([table[1].sum(), table[:, 1].sum()], stats.positive[[i, j]])
        matches.append(table.trace())
    assert_allclose(np.mean(matches), stats.agreement)
    assert_allclose(stats.positive, model.exact())
    assert_allclose(stats.magnetization.sum(), 1)
    assert_allclose(
        stats.magnetization @ np.linspace(-1, 1, 10), 2 * stats.positive.mean() - 1, atol=1e-12
    )
    if zero_fields:
        assert_allclose(stats.positive, 0.5)
        assert_allclose(stats.magnetization, stats.magnetization[::-1])
    if coupling == 0:
        assert_allclose(stats.positive, expit(2 * model.fields))
        assert_allclose(stats.agreement, product_agreement(np.tanh(model.fields), PAIRS))
        assert_allclose(stats.log_z, np.logaddexp(model.fields, -model.fields).sum())


def test_grid_geometry_is_independent_of_coupling():
    assert len(PAIRS) == 12
    assert set(map(tuple, grid_pairs((2, 3)))) == {
        (0, 1),
        (1, 2),
        (3, 4),
        (4, 5),
        (0, 3),
        (1, 4),
        (2, 5),
    }
    fair = grid(np.zeros((3, 3)), 0).exact_stats(PAIRS)
    assert_allclose(fair.magnetization, [comb(9, k) / 512 for k in range(10)])
    assert_allclose(fair.agreement, 0.5)
    coupled = grid(np.zeros((3, 3)), 0.85).exact_stats(PAIRS)
    assert coupled.agreement > 0.9
    assert_allclose(product_agreement(2 * coupled.positive - 1, PAIRS), 0.5)


def test_strong_fields_and_enumeration_limit():
    model = grid([[1000, -1000]], 1)
    stats = model.exact_stats([(0, 1)])
    assert_allclose(stats.log_z, 1999)
    assert_allclose(stats.positive, [1, 0])
    assert_allclose(stats.magnetization, [0, 1, 0])
    assert stats.agreement == 0
    with pytest.raises(ValueError, match="16"):
        grid(np.zeros((1, 17)), 0).exact_stats([(0, 1)])


@pytest.mark.parametrize("bad", [[], [(0, 0)], [(0, 2)], [(-1, 1)], [(0.5, 1)]])
def test_invalid_pairs(bad):
    with pytest.raises(ValueError, match="pairs"):
        agreement([1, -1], bad)
