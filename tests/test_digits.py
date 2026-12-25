from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from probabilistic_models_lab.digits import (
    digit_data,
    fit_classifier,
    fit_temperature,
    hide_center,
    metrics,
    probabilities,
)


@pytest.mark.parametrize("tree", [True, False])
def test_missing_pixels_match_exact_inference_for_every_pattern(tree):
    x = np.array([[1, 0, 1], [1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]])
    model = fit_classifier(x, [0, 0, 0, 1, 1, 1, 1], bins=2, tree=tree)
    if tree:
        assert sum(model.parents == -1) == 1
        for j, i in enumerate(model.order[1:], 1):
            assert model.parents[i] in model.order[:j]
    network = model.as_network()
    patterns = np.array(list(product([-1, 0, 1], repeat=3)))
    logits = model.log_joint(patterns)
    assert_allclose(np.exp(logits[0]), model.prior)
    for row, logit in zip(patterns, logits, strict=True):
        q = network.query("class", {f"x{i}": v for i, v in enumerate(row) if v != -1})
        assert_allclose(logit, q.posterior.log_values + q.log_mass)


def test_tree_selects_dependent_pair_and_smooths_counts():
    # The class and third feature vary independently of the identical first pair.
    rows = np.array(list(product([0, 1], repeat=3)))
    model = fit_classifier(rows[:, [0, 0, 1]], rows[:, 2], bins=2, tree=True)
    assert model.parents[1] == 0 or model.parents[0] == 1
    for table in model.tables:
        assert table.min() > 0
        assert_allclose(table.sum(-1), 1)


def test_calibration_preserves_predictions_and_reduces_validation_loss():
    scores = np.array([[8.0, 0], [0, 7], [0, 12], [11, 0], [9, 0]])
    labels = np.array([0, 1, 0, 0, 0])
    temp = fit_temperature(scores, labels)
    p = probabilities(scores)
    calibrated = probabilities(scores, temp)
    assert_allclose(calibrated.sum(1), 1.0)
    assert_array_equal(p.argmax(1), calibrated.argmax(1))
    assert metrics(calibrated, labels)["log_loss"] < metrics(p, labels)["log_loss"]


def test_digit_split_mask_and_performance():
    (train, y), (val, _), (test, labels) = digit_data()
    assert (len(train), len(val), len(test)) == (1257, 270, 270)
    original = test.copy()
    hidden = hide_center(test)
    assert_array_equal(test, original)
    assert np.all((hidden == -1).sum(1) == 16)
    mask = np.ones((8, 8), bool)
    mask[:, 3:5] = False
    assert_array_equal(hidden[:, mask.ravel()], original[:, mask.ravel()])
    model = fit_classifier(train, y, tree=True)
    p = model.predict_proba(test)
    assert_allclose(p.sum(1), 1)
    assert metrics(p, labels)["accuracy"] > 0.90


def test_invalid_labels_pixels_and_temperatures():
    with pytest.raises(ValueError):
        fit_classifier([[0], [1]], [1, 2])
    with pytest.raises(ValueError):
        fit_classifier([[-1], [0]], [0, 1])
    with pytest.raises(ValueError):
        probabilities([[0.2, 0.3]], 0)
