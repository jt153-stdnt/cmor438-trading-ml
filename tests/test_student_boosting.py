"""Tests for the student gradient boosting models."""

import numpy as np
import pytest
from sklearn import ensemble as sk_ensemble

from dsm_project.algorithms.student.boosting import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from dsm_project.algorithms.student.trees import DecisionTreeRegressor


def make_data(seed: int = 438) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Continuous features, a noisy nonlinear target, and binary labels."""

    rng = np.random.default_rng(seed)
    features = rng.normal(size=(300, 4))
    signal = np.where(features[:, 0] > 0.0, 2.0 * features[:, 1], -features[:, 2])
    targets = signal + rng.normal(0.0, 1.0, 300)
    labels = (targets > 0.5).astype(int)
    return features, targets, labels


def test_zero_rounds_predicts_the_mean_and_the_base_rate() -> None:
    features, targets, labels = make_data()

    regressor = GradientBoostingRegressor(n_estimators=0).fit(features, targets)
    classifier = GradientBoostingClassifier(n_estimators=0).fit(features, labels)

    np.testing.assert_allclose(regressor.predict(features), targets.mean())
    np.testing.assert_allclose(classifier.predict_proba(features)[:, 1], labels.mean())


def test_one_full_step_equals_mean_plus_a_tree_on_the_residuals() -> None:
    features, targets, _ = make_data()

    model = GradientBoostingRegressor(n_estimators=1, learning_rate=1.0, max_depth=2)
    model.fit(features, targets)
    tree = DecisionTreeRegressor(max_depth=2).fit(features, targets - targets.mean())

    np.testing.assert_allclose(
        model.predict(features), targets.mean() + tree.predict(features)
    )


def test_hand_computed_newton_leaf_step() -> None:
    # Base rate 1/2 gives F0 = 0 and p = 1/2, so a pure leaf of 2 positives has
    # step (1/2 + 1/2) / (1/4 + 1/4) = 2.
    features = np.array([[1.0], [2.0], [3.0], [4.0]])
    labels = np.array([0, 0, 1, 1])

    model = GradientBoostingClassifier(n_estimators=1, learning_rate=1.0, max_depth=1)
    model.fit(features, labels)

    assert model.init_ == pytest.approx(0.0)
    np.testing.assert_allclose(model.decision_function(features), [-2, -2, 2, 2])


@pytest.mark.parametrize("estimator", ["regressor", "classifier"])
def test_training_loss_decreases_every_round(estimator) -> None:
    features, targets, labels = make_data()
    if estimator == "regressor":
        model = GradientBoostingRegressor(n_estimators=30).fit(features, targets)
    else:
        model = GradientBoostingClassifier(n_estimators=30).fit(features, labels)

    assert model.train_loss_.shape == (30,)
    assert np.all(np.diff(model.train_loss_) < 0.0)


@pytest.mark.parametrize(
    "settings",
    [
        {"min_samples_leaf": 5},
        {
            "max_depth": 2,
            "learning_rate": 0.3,
            "n_estimators": 50,
            "min_samples_leaf": 5,
        },
    ],
)
def test_regressor_matches_sklearn(settings) -> None:
    # Leaves of at least 5 rows avoid tied splits, which sklearn breaks at random.
    features, targets, _ = make_data()
    queries = make_data(seed=7)[0]

    ours = GradientBoostingRegressor(**settings).fit(features, targets)
    trusted = sk_ensemble.GradientBoostingRegressor(random_state=0, **settings)
    trusted.fit(features, targets)

    np.testing.assert_allclose(ours.predict(queries), trusted.predict(queries))
    np.testing.assert_allclose(ours.train_loss_, trusted.train_score_)


@pytest.mark.parametrize(
    "settings", [{"min_samples_leaf": 5}, {"max_depth": 2, "n_estimators": 30}]
)
def test_classifier_matches_sklearn(settings) -> None:
    features, _, labels = make_data()
    queries = make_data(seed=7)[0]

    ours = GradientBoostingClassifier(**settings).fit(features, labels)
    trusted = sk_ensemble.GradientBoostingClassifier(random_state=0, **settings)
    trusted.fit(features, labels)

    np.testing.assert_allclose(
        ours.predict_proba(queries), trusted.predict_proba(queries), atol=1e-10
    )
    np.testing.assert_array_equal(ours.predict(queries), trusted.predict(queries))


def test_probability_contract_and_string_labels() -> None:
    features, _, labels = make_data()
    names = np.where(labels == 1, "high", "calm")

    model = GradientBoostingClassifier(n_estimators=20).fit(features, names)
    probabilities = model.predict_proba(features)

    assert list(model.classes_) == ["calm", "high"]
    assert probabilities.shape == (len(names), 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert set(model.predict(features)) <= {"calm", "high"}


def test_subsample_is_reproducible_with_random_state() -> None:
    features, targets, _ = make_data()

    first = GradientBoostingRegressor(subsample=0.5, random_state=3)
    second = GradientBoostingRegressor(subsample=0.5, random_state=3)
    other = GradientBoostingRegressor(subsample=0.5, random_state=4)

    first_predictions = first.fit(features, targets).predict(features)
    np.testing.assert_array_equal(
        first_predictions, second.fit(features, targets).predict(features)
    )
    assert not np.allclose(
        first_predictions, other.fit(features, targets).predict(features)
    )


def test_feature_importances_favor_the_informative_feature() -> None:
    features, _, _ = make_data()
    targets = 3.0 * (features[:, 2] > 0.0)

    model = GradientBoostingRegressor(n_estimators=20).fit(features, targets)

    assert model.feature_importances_.sum() == pytest.approx(1.0)
    assert np.argmax(model.feature_importances_) == 2


@pytest.mark.parametrize(
    "estimator", [GradientBoostingRegressor, GradientBoostingClassifier]
)
def test_use_before_fit_is_rejected(estimator) -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        estimator().predict([[1.0]])


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"n_estimators": -1}, "n_estimators"),
        ({"n_estimators": 2.5}, "n_estimators"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"learning_rate": np.inf}, "learning_rate"),
        ({"subsample": 0.0}, "subsample"),
        ({"subsample": 1.5}, "subsample"),
        ({"max_depth": -1}, "max_depth"),
    ],
)
def test_invalid_parameters_are_rejected(parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        GradientBoostingRegressor(**parameters).fit([[1.0], [2.0]], [1.0, 2.0])


def test_non_binary_labels_are_rejected() -> None:
    with pytest.raises(ValueError, match="exactly two classes"):
        GradientBoostingClassifier().fit([[1.0], [2.0], [3.0]], [0, 1, 2])


@pytest.mark.parametrize(
    ("features", "targets", "message"),
    [
        ([1.0, 2.0], [1.0, 2.0], "two-dimensional"),
        ([[1.0], [2.0]], [1.0], "one value per observation"),
        ([[1.0], [np.nan]], [1.0, 2.0], "finite"),
        ([[1.0], [2.0]], [1.0, np.inf], "finite"),
    ],
)
def test_invalid_training_data_is_rejected(features, targets, message) -> None:
    with pytest.raises(ValueError, match=message):
        GradientBoostingRegressor().fit(features, targets)


def test_wrong_feature_count_at_prediction_is_rejected() -> None:
    model = GradientBoostingRegressor(n_estimators=2).fit([[1.0], [2.0]], [1.0, 2.0])

    with pytest.raises(ValueError, match="expected 1 features"):
        model.predict([[1.0, 2.0]])