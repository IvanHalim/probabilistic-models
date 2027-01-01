from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from probabilistic_models_lab.ising import agreement, grid, grid_pairs
from probabilistic_models_lab.mixing import (
    diagnostics,
    flip_log_acceptance,
    mode_switches,
    sample_chains,
)


def test_flip_detailed_balance_with_fields():
    model = grid([[0.4, -0.8, 0.2]], 0.7)

    def flux(state):
        score = model.fields @ state + 0.5 * state @ model.J @ state
        log_alpha = flip_log_acceptance(model, state)
        assert log_alpha <= 0
        return np.exp(score + log_alpha)

    for s in np.array(list(product((-1, 1), repeat=3))):
        assert_allclose(flux(s), flux(-s))
        assert max(flip_log_acceptance(model, s), flip_log_acceptance(model, -s)) == 0


def test_local_baseline_matches_separate_gibbs_runs():
    model = grid([[0.2, 0.3], [-0.1, 0.4]], 0.4)
    starts = np.ones((4, 4), dtype=np.int8)
    local = sample_chains(model, 30, 6, 19, starts)
    assert local.acceptance_rate is None
    assert_array_equal(local.proposed, 0)
    assert_array_equal(local.accepted, 0)
    for i, stream in enumerate(np.random.SeedSequence(19).spawn(4)):
        rng = np.random.default_rng(stream.spawn(2)[0])
        expected = model.gibbs(30, 6, rng, chains=1, initial=starts[i : i + 1])
        assert_array_equal(local.samples[i], expected[0])
    assert_array_equal(starts, 1)


def test_forced_flip_and_rejection():
    starts = np.ones((4, 3))
    fair = grid([[0, 0, 0]], 0)
    # At J=0 each local sweep forgets the previous state. Pair the local draws.
    local = sample_chains(fair, 20, 3, 7, starts)
    flipped = sample_chains(fair, 20, 3, 7, starts, 1.0)
    assert_array_equal(flipped.samples, -local.samples)
    assert_array_equal(flipped.proposed, 23)
    assert_array_equal(flipped.accepted, 23)
    assert flipped.acceptance_rate == 1

    strong = grid([[1000, -1000, 1000]], 0.5)
    rejected = sample_chains(strong, 20, 3, 7, starts, 1.0)
    assert rejected.acceptance_rate == 0
    assert_array_equal(rejected.samples, np.tile([1, -1, 1], (4, 20, 1)))


def test_joint_transition_reproducible_and_valid():
    model = grid([[0.2, -0.1, 0.3]], 0.5)
    starts = np.array([[-1] * 3, [1] * 3] * 2)
    run = sample_chains(model, 50, 10, 41, starts, 0.4)
    again = sample_chains(model, 50, 10, 41, starts, 0.4)
    assert_array_equal(run.samples, again.samples)
    assert_array_equal(run.accepted, again.accepted)
    assert_array_equal(run.proposed, again.proposed)
    assert run.samples.shape == (4, 50, 3)
    assert np.isin(run.samples, [-1, 1]).all()
    assert (run.accepted <= run.proposed).all()
    assert (run.proposed <= 60).all()


def test_hybrid_targets_the_joint_distribution_with_nonzero_fields():
    # Check the composed kernel against the complete eight-state distribution.
    model = grid([[0.5, -0.2, 0.3]], 0.4)
    starts = np.array([[-1] * 3, [1] * 3] * 2)
    run = sample_chains(model, 2500, 100, 19, starts, flip_probability=0.6)
    states = np.array(list(product((-1, 1), repeat=3)))
    weights = np.exp([model.fields @ s + 0.5 * s @ model.J @ s for s in states])
    observed = [(run.samples == s).all(axis=-1).mean() for s in states]
    assert_allclose(observed, weights / weights.sum(), atol=0.025)


def test_flip_is_invisible_to_agreement():
    pairs = grid_pairs((3, 3))
    states = np.array(list(product((-1, 1), repeat=9)))
    assert_array_equal(agreement(states, pairs), agreement(-states, pairs))
    assert_array_equal(mode_switches(np.stack([states.mean(1), -states.mean(1)], axis=1)), 1)


@pytest.mark.parametrize(
    "bad",
    [
        {"draws": 0},
        {"burn": -1},
        {"initial": [[0, 1]]},
        {"initial": [1, -1]},
        {"initial": [[1, 1, 1]]},
        {"flip_probability": -0.1},
        {"flip_probability": 1.1},
        {"flip_probability": np.nan},
    ],
)
def test_invalid_runs(bad):
    options = {"draws": 10, "burn": 0, "seed": 7, "initial": [[1, 1]]}
    with pytest.raises(ValueError):
        sample_chains(grid([[0, 0]], 0.4), **(options | bad))


def test_diagnostics_by_hand():
    # Every half has W = 6/5 and pooled variance 1. At lag one, three
    # net matching products give gamma(1) = 3/6, hence rho(1) = 0.3.
    # The next pair is negative, so tau = 1 + 2 * 0.3 = 1.6.
    x = np.tile([-1, -1, -1, 1, 1, 1], (2, 2))
    assert_allclose(diagnostics(x), (np.sqrt(5 / 6), 24 / 1.6))
    assert_allclose(diagnostics(np.insert(x, 6, 99, axis=1)), diagnostics(x))
    # Negative serial dependence cannot inflate the capped estimate.
    assert diagnostics(np.tile([-1, 1], (2, 6)))[1] == 24


def test_diagnostic_edge_cases():
    assert diagnostics(np.ones((4, 3))) == (None, None)
    assert diagnostics(np.arange(10)[None, :]) == (None, None)
    assert diagnostics(np.full((4, 12), 0.1)) == (None, None)
    assert diagnostics(np.tile([-1] * 5 + [1] * 5, (4, 1))) == (None, None)
    with pytest.raises(ValueError):
        diagnostics([[np.nan] * 4] * 2)
    assert_array_equal(mode_switches([[1, 0, 1, -1, 0, 1], [0] * 6]), [2, 0])
