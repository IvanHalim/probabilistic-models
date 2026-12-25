from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose

from probabilistic_models_lab.discrete import (
    BayesNet,
    Factor,
    binary,
    eliminate,
    incident_network,
)
from probabilistic_models_lab.experiments import small_grid
from probabilistic_models_lab.ising import Ising, grid, noisy_grid, split_rhat


def test_named_axes_and_conditioning():
    x = np.arange(1, 7).reshape(2, 3)
    y = np.arange(1, 13).reshape(4, 3)
    joint = Factor(("a", "b"), x) * Factor(("c", "b"), y)
    assert joint.scope == ("a", "b", "c")
    assert_allclose(joint.sum_out("b").values, x @ y.T)
    assert_allclose(joint.restrict({"c": 3}).reorder(("b", "a")).values, (x * y[3]).T)


def test_joint_and_marginal_against_brute_force():
    model = incident_network()
    joint = np.zeros((2, 2))
    for load, network, slow, retry, timeout in product([0, 1], repeat=5):
        if not (slow and timeout):
            continue
        p = [0.88, 0.12][load] * [0.92, 0.08][network]
        p *= [[0.01, 0.8], [0.72, 0.98]][load][network] * [0.03, 0.85][network]
        joint[retry, load] += p * [0.30, 0.70][retry]
    out = model.query(("retry", "load"), {"timeout": 1, "slow": 1})
    assert_allclose(np.exp(out.log_mass), joint.sum())
    assert_allclose(out.posterior.values, joint / joint.sum())
    assert_allclose(model.query([]).log_mass, 0, atol=1e-14)


def test_do_cuts_incoming_edges_but_leaves_children():
    model = incident_network()
    assert model.query("load", {"slow": 1}).posterior.values[1] > 0.5
    forced = model.intervene({"slow": 1})
    assert_allclose(forced.query("load").posterior.values[1], 0.12)
    assert_allclose(forced.query("retry").posterior.values[1], 0.70)
    assert_allclose(forced.query("slow").posterior.values, [0, 1])


def test_ancestral_samples_and_non_topological_input():
    model = BayesNet(reversed(incident_network().tables))
    x = model.sample(30000, np.random.default_rng(7))
    assert abs(x["slow"].mean() - model.query("slow").posterior.values[1]) < 0.01
    assert abs(x["retry"][x["slow"] == 1].mean() - 0.7) < 0.03


def test_elimination_orders_and_cell_guard():
    nodes = [f"leaf{i}" for i in range(8)]
    model = BayesNet([binary("h", 0.3), *(binary(("h", n), [0.2, 0.6]) for n in nodes)])
    cheap = model.query(nodes[0])
    expensive = model.query(nodes[0], order=["h", *nodes[1:]])
    assert_allclose(cheap.posterior.values, expensive.posterior.values)
    assert cheap.peak_cells == 4
    assert expensive.peak_cells == 2**9
    with pytest.raises(MemoryError):
        model.query(nodes[0], order=["h", *nodes[1:]], max_cells=50)


def test_log_space_carries_tiny_weights():
    ans = eliminate([Factor("x", [1e-250, 2e-250])] * 3, "x")
    assert_allclose(ans.posterior.values, [1 / 9, 8 / 9])
    assert_allclose(ans.log_mass, np.log(9) + 3 * np.log(1e-250))


@pytest.mark.parametrize(
    "build",
    [
        lambda: Factor("x", [-1, 1]),
        lambda: Factor(("x", "x"), np.ones((2, 2))),
        lambda: Factor("x", [1, 2]) * Factor("x", [1, 2, 3]),
        lambda: BayesNet([Factor("x", [0.4, 0.4])]),
        lambda: BayesNet([binary(("x", "y"), [0.3, 0.7]), binary(("y", "x"), [0.5, 0.5])]),
        lambda: BayesNet([binary(("x", "y"), [0.3, 0.7])]),
        lambda: incident_network().query("network", {"network": 1}),
        lambda: incident_network().query("network", {"slow": -1}),
        lambda: incident_network().query("load", order=["slow"]),
        lambda: eliminate([Factor("x", [1, 0])], [], {"x": 1}),
    ],
)
def test_bad_factors_and_queries(build):
    with pytest.raises(ValueError):
        build()


def test_bp_on_tree_and_independent_nodes():
    for J in [0, 0.5, -0.8]:
        model = grid([[0.3, -0.1, 0, 0.1, -0.3]], J)
        bp = model.propagate()
        assert bp.converged
        assert_allclose(bp.positive, model.exact(), atol=1e-9)


def test_convergence_does_not_guarantee_accuracy_on_cycle():
    model = small_grid(0.85)
    exact = model.exact()
    by_factor = [eliminate(model.factors(), f"s{i}").posterior.values[1] for i in range(9)]
    assert_allclose(exact, by_factor)
    bp = model.propagate(damping=0.25)
    assert bp.converged
    assert np.mean(abs(exact - bp.positive)) > 0.3
    assert not model.propagate(max_steps=1, damping=0.99999999).converged


def test_gibbs_marginals_and_split_diagnostic():
    model = grid([[0.2, -0.3], [0.4, 0.2]], 0.2)
    samples = model.gibbs(1500, 100, np.random.default_rng(7))
    assert_allclose((samples > 0).mean((0, 1)), model.exact(), atol=0.035)
    assert split_rhat(samples.mean(2)) < 1.04
    assert np.isinf(split_rhat(np.ones((4, 10))))


def test_pixel_model_with_zero_coupling():
    model = noisy_grid([[1, -1]], flip=0.2, coupling=0)
    assert_allclose(model.exact(), [0.8, 0.2])


def test_invalid_interaction_and_large_enumeration():
    with pytest.raises(ValueError):
        Ising([0, 0], [[0, 1], [2, 0]])
    with pytest.raises(ValueError, match="16"):
        grid(np.zeros((4, 5)), 0.5).exact()
