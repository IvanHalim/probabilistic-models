from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from probabilistic_models_lab.discrete import binary
from probabilistic_models_lab.dynamic import TwoSlice, service_dbn
from probabilistic_models_lab.markov import CategoricalHMM, baum_welch, latency_hmm


def enumerate_paths(model, obs):
    paths = np.array(list(product(range(len(model.initial)), repeat=len(obs))))
    weights = model.initial[paths[:, 0]].copy()
    for t, o in enumerate(obs):
        if t:
            weights *= model.transition[paths[:, t - 1], paths[:, t]]
        if o != -1:
            weights *= model.emission[paths[:, t], o]
    return paths, weights


@pytest.mark.parametrize("obs", [[0, 0, 0, 1, 2], [1], [2, -1, 0, 2], [-1, -1, -1]])
def test_exact_chain_by_path_enumeration(obs):
    model = latency_hmm()
    paths, w = enumerate_paths(model, obs)
    f = model.infer(obs)
    assert_allclose(np.exp(f.log_likelihood), w.sum())
    assert_allclose(f.smoothed[:, 1], w @ paths / w.sum())
    for t in range(len(obs)):
        prefixes, v = enumerate_paths(model, obs[: t + 1])
        assert_allclose(f.filtered[t, 1], v @ prefixes[:, -1] / v.sum())
    assert_allclose(f.pairs.sum(2), f.smoothed[:-1])
    assert_allclose(f.pairs.sum(1), f.smoothed[1:])
    path, log_joint = model.decode(obs)
    assert_array_equal(path, paths[w.argmax()])
    assert_allclose(log_joint, np.log(w.max()))


def test_best_path_can_differ_from_posterior_mode():
    obs = [0, 0, 0, 1, 2]
    model = latency_hmm()
    assert np.any(model.decode(obs)[0] != model.infer(obs).smoothed.argmax(1))


def test_missing_is_prediction_and_long_sequence_stays_finite():
    model = latency_hmm()
    out = model.infer([2, -1] + [0, 1, 2] * 1000)
    assert_allclose(out.log_scores[1], 0, atol=1e-12)
    assert_allclose(out.filtered[1], out.filtered[0] @ model.transition)
    assert np.isfinite(out.log_likelihood)
    assert_allclose(out.smoothed.sum(1), 1)


@pytest.mark.parametrize("method", ["infer", "decode"])
def test_impossible_evidence(method):
    model = CategoricalHMM([1, 0], np.eye(2), np.eye(2))
    with pytest.raises(ValueError):
        getattr(model, method)([0, 1])


@pytest.mark.parametrize("invalid", [[], [-2], [3], [0.5], [[0]]])
def test_bad_observation(invalid):
    with pytest.raises(ValueError):
        latency_hmm().infer(invalid)


def test_training_likelihood_matches_returned_parameters():
    rng = np.random.default_rng(17)
    xs = [latency_hmm().sample(55, rng)[1] for _ in range(4)]
    xs[2][::5] = -1
    model = CategoricalHMM.random(2, 3, rng)
    fit, history = baum_welch(model, xs, max_iter=15)
    assert np.all(np.diff(history) >= -1e-9)
    assert history[-1] > history[0]
    for m, expected in [(model, history[0]), (fit, history[-1])]:
        assert_allclose(sum(m.infer(x).log_likelihood for x in xs), expected)


def test_no_transitions_between_sequences_and_no_phantom_emissions():
    model = latency_hmm()
    fit, _ = baum_welch(model, [[0], [2], [-1]])
    assert_allclose(fit.transition, model.transition)
    fit, _ = baum_welch(model, [[-1, -1, -1]])
    assert_allclose(fit.emission, model.emission)


def test_unrolled_independent_solution():
    dbn = service_dbn()
    rows = [{"slow": 1}, {}, {"timeout": 1}, {"timeout": 0, "slow": 0}]
    evidence = {f"{k}@{t}": v for t, row in enumerate(rows) for k, v in row.items()}
    dag = dbn.unroll(len(rows))
    result = dbn.infer(rows)
    for t in range(len(rows)):
        q = dag.query([f"load@{t}", f"network@{t}"], evidence)
        assert_allclose(result.smoothed[t], q.posterior.values.ravel())
        assert_allclose(result.log_likelihood, q.log_mass)
        assert_allclose(dbn.marginal(result.smoothed, "load")[t], q.posterior.values.sum(1))
    path, score = dbn.decode(rows)
    state = {f"{v}@{t}": path[t, i] for t in range(len(rows)) for i, v in enumerate(dbn.names)}
    assert_allclose(score, dag.query((), evidence | state).log_mass)


def test_bad_sensor_or_joint_state_budget():
    with pytest.raises(ValueError, match="Unknown sensor"):
        service_dbn().infer([{"noise": 1}])
    initial = [binary("s", 0.2)]
    transition = [binary(("-s", "s"), [0.2, 0.7])]
    with pytest.raises(ValueError, match="Sensors"):
        TwoSlice(initial, transition, [binary(("s", "-y"), [0.1, 0.4])])
    with pytest.raises(ValueError, match="Too many"):
        TwoSlice(initial, transition, [], max_states=1)
