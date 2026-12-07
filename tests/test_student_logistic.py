"""Tests for the student gradient-descent logistic regression."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.logistic import (
    GradientDescentLogisticRegression,
    log_loss_terms,
    sigmoid,
)


def make_classification_data(seed: int = 438) -> tuple[np.ndarray, np.ndarray]:
    """Two informative features on different scales with overlapping classes."""

    rng = np.random.default_rng(seed)
    features = np.column_stack(
        [rng.normal(100.0, 30.0, 300), rng.normal(4.0, 2.0, 300)]
    )
    log_odds = 0.04 * (features[:, 0] - 100.0) - 0.5 * (features[:, 1] - 4.0)
    labels = (rng.random(300) < sigmoid(log_odds)).astype(int)
    return features, labels


def test_sigmoid_is_stable_for_extreme_scores() -> None:
    values = sigmoid(np.array([-1000.0, 0.0, 1000.0]))

    np.testing.assert_allclose(values, [0.0, 0.5, 1.0])
    assert np.isfinite(values).all()


def test_log_loss_is_finite_for_confident_mistakes() -> None:
    losses = log_loss_terms(np.array([1.0, 0.0]), np.array([-1000.0, 1000.0]))

    np.testing.assert_allclose(losses, [1000.0, 1000.0])


def test_constant_feature_learns_the_base_rate() -> None:
    features = np.ones((8, 1))
    labels = np.array([0, 0, 0, 0, 0, 0, 1, 1])

    model = GradientDescentLogisticRegression().fit(features, labels)

    # With no informative feature, the best probability is the class rate 2/8.
    np.testing.assert_allclose(model.predict_proba(features)[:, 1], 0.25, atol=1e-6)


def test_matches_sklearn_with_l2_penalty() -> None:
    features, labels = make_classification_data()
    penalty = 0.01
    standardized = StandardScaler().fit_transform(features)

    ours = GradientDescentLogisticRegression(l2_penalty=penalty, tolerance=1e-9)
    ours.fit(features, labels)
    # sklearn minimizes C * sum(log loss) + ||w||^2 / 2, so C = 1 / (penalty * n).
    trusted = LogisticRegression(C=1.0 / (penalty * len(labels)), tol=1e-10)
    trusted.fit(standardized, labels)

    np.testing.assert_allclose(
        ours.predict_proba(features), trusted.predict_proba(standardized), atol=1e-5
    )


def test_balanced_class_weight_matches_sklearn() -> None:
    features, labels = make_classification_data()
    labels = (features[:, 0] > 140).astype(int)  # rare positive class
    features = features + np.random.default_rng(0).normal(0.0, 20.0, features.shape)
    penalty = 0.01
    standardized = StandardScaler().fit_transform(features)

    ours = GradientDescentLogisticRegression(
        l2_penalty=penalty, class_weight="balanced", tolerance=1e-9
    ).fit(features, labels)
    trusted = LogisticRegression(
        C=1.0 / (penalty * len(labels)), class_weight="balanced", tol=1e-10
    ).fit(standardized, labels)

    np.testing.assert_allclose(
        ours.predict_proba(features), trusted.predict_proba(standardized), atol=1e-5
    )


def test_loss_never_increases() -> None:
    features, labels = make_classification_data()

    model = GradientDescentLogisticRegression().fit(features, labels)

    assert np.all(np.diff(model.loss_history_) <= 1e-12)


def test_output_contract_and_determinism() -> None:
    features, labels = make_classification_data()

    first = GradientDescentLogisticRegression().fit(features, labels)
    second = GradientDescentLogisticRegression().fit(features, labels)
    probabilities = first.predict_proba(features)

    assert probabilities.shape == (len(labels), 2)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert set(first.predict(features)) <= {0, 1}
    np.testing.assert_array_equal(first.coef_, second.coef_)


def test_string_labels_are_supported() -> None:
    features, labels = make_classification_data()
    named = np.where(labels == 1, "high", "calm")

    model = GradientDescentLogisticRegression().fit(features, named)

    assert list(model.classes_) == ["calm", "high"]
    assert set(model.predict(features)) <= {"calm", "high"}


def test_predict_before_fit_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        GradientDescentLogisticRegression().predict([[1.0]])


@pytest.mark.parametrize(
    ("features", "labels", "message"),
    [
        ([1.0, 2.0], [0, 1], "two-dimensional"),
        ([[1.0], [2.0]], [0], "one value per observation"),
        ([[1.0], [np.nan]], [0, 1], "finite"),
        ([[1.0], [2.0], [3.0]], [0, 1, 2], "exactly two classes"),
        ([[1.0], [2.0]], [1, 1], "exactly two classes"),
    ],
)
def test_invalid_training_data_is_rejected(features, labels, message) -> None:
    with pytest.raises(ValueError, match=message):
        GradientDescentLogisticRegression().fit(features, labels)


@pytest.mark.parametrize(
    "parameters",
    [
        {"learning_rate": 0.0},
        {"max_iterations": 0},
        {"tolerance": -1.0},
        {"l2_penalty": -0.1},
        {"class_weight": "heavy"},
    ],
)
def test_invalid_parameters_are_rejected(parameters) -> None:
    with pytest.raises(ValueError):
        GradientDescentLogisticRegression(**parameters).fit([[1.0], [2.0]], [0, 1])


def test_wrong_feature_count_at_prediction_is_rejected() -> None:
    model = GradientDescentLogisticRegression().fit([[1.0], [2.0]], [0, 1])

    with pytest.raises(ValueError, match="expected 1 features"):
        model.predict([[1.0, 2.0]])