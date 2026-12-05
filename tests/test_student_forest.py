"""Tests for the student random forests."""

import numpy as np
import pytest
from sklearn import ensemble as sk_ensemble

from dsm_project.algorithms.student.forest import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)


def make_data(seed: int = 438) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Continuous features, a noisy nonlinear target, and 3 classes."""

    rng = np.random.default_rng(seed)
    features = rng.normal(size=(300, 4))
    signal = np.where(features[:, 0] > 0.0, 2.0 * features[:, 1], -features[:, 2])
    targets = signal + rng.normal(0.0, 1.0, 300)
    labels = np.digitize(targets, np.quantile(targets, [1 / 3, 2 / 3]))
    return features, targets, labels


def test_one_tree_without_bootstrap_equals_a_single_tree() -> None:
    features, targets, labels = make_data()
    settings = {"max_depth": 4, "max_features": None}

    forest = RandomForestRegressor(n_estimators=1, bootstrap=False, **settings)
    tree = DecisionTreeRegressor(**settings)
    np.testing.assert_allclose(
        forest.fit(features, targets).predict(features),
        tree.fit(features, targets).predict(features),
    )

    forest = RandomForestClassifier(n_estimators=1, bootstrap=False, **settings)
    tree = DecisionTreeClassifier(**settings)
    np.testing.assert_allclose(
        forest.fit(features, labels).predict_proba(features),
        tree.fit(features, labels).predict_proba(features),
    )


def test_prediction_is_the_average_of_the_trees() -> None:
    features, targets, _ = make_data()

    forest = RandomForestRegressor(n_estimators=5, random_state=0)
    forest.fit(features, targets)
    by_hand = np.mean([tree.predict(features) for tree in forest.estimators_], axis=0)

    np.testing.assert_allclose(forest.predict(features), by_hand)


def test_forest_beats_a_single_deep_tree_on_new_data() -> None:
    features, targets, _ = make_data()
    new_features, new_targets, _ = make_data(seed=7)

    tree = DecisionTreeRegressor().fit(features, targets)
    forest = RandomForestRegressor(n_estimators=50, random_state=0)
    forest.fit(features, targets)

    tree_mse = np.mean((tree.predict(new_features) - new_targets) ** 2)
    forest_mse = np.mean((forest.predict(new_features) - new_targets) ** 2)
    assert forest_mse < 0.8 * tree_mse


def test_accuracy_is_close_to_sklearn() -> None:
    features, _, labels = make_data()
    new_features, _, new_labels = make_data(seed=7)

    ours = RandomForestClassifier(n_estimators=100, random_state=0)
    trusted = sk_ensemble.RandomForestClassifier(n_estimators=100, random_state=0)
    ours.fit(features, labels)
    trusted.fit(features, labels)

    # Different random number generators give different forests, so we
    # compare quality rather than exact predictions.
    our_accuracy = np.mean(ours.predict(new_features) == new_labels)
    trusted_accuracy = np.mean(trusted.predict(new_features) == new_labels)
    assert abs(our_accuracy - trusted_accuracy) < 0.06


def test_random_state_makes_the_forest_reproducible() -> None:
    features, targets, _ = make_data()

    first = RandomForestRegressor(n_estimators=10, random_state=3)
    second = RandomForestRegressor(n_estimators=10, random_state=3)
    other = RandomForestRegressor(n_estimators=10, random_state=4)

    first_predictions = first.fit(features, targets).predict(features)
    np.testing.assert_array_equal(
        first_predictions, second.fit(features, targets).predict(features)
    )
    assert not np.allclose(
        first_predictions, other.fit(features, targets).predict(features)
    )


def test_probability_contract() -> None:
    features, _, labels = make_data()

    probabilities = (
        RandomForestClassifier(n_estimators=10, random_state=0)
        .fit(features, labels)
        .predict_proba(features)
    )

    assert probabilities.shape == (len(labels), 3)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_rare_class_missing_from_a_bootstrap_sample_is_handled() -> None:
    # "alert" sorts first and appears once, so many bootstrap samples miss it.
    # Those trees must put their probability in the "calm" column, not column 0.
    features = np.arange(20.0).reshape(-1, 1)
    labels = np.array(["alert"] + ["calm"] * 19)

    model = RandomForestClassifier(n_estimators=50, random_state=0)
    probabilities = model.fit(features, labels).predict_proba(features)

    assert probabilities.shape == (20, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities[5:, 0].max() < 0.1
    assert (model.predict(features[5:]) == "calm").all()


def test_feature_importances_favor_the_informative_feature() -> None:
    features, _, _ = make_data()
    targets = 3.0 * (features[:, 2] > 0.0)

    model = RandomForestRegressor(n_estimators=20, random_state=0)
    model.fit(features, targets)

    assert model.feature_importances_.sum() == pytest.approx(1.0)
    assert np.argmax(model.feature_importances_) == 2


@pytest.mark.parametrize("estimator", [RandomForestRegressor, RandomForestClassifier])
def test_use_before_fit_is_rejected(estimator) -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        estimator().predict([[1.0]])


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"n_estimators": 0}, "n_estimators"),
        ({"n_estimators": 2.5}, "n_estimators"),
        ({"bootstrap": "yes"}, "bootstrap"),
        ({"max_depth": -1}, "max_depth"),
        ({"max_features": 0}, "max_features"),
    ],
)
def test_invalid_parameters_are_rejected(parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        RandomForestRegressor(**parameters).fit([[1.0], [2.0]], [1.0, 2.0])


@pytest.mark.parametrize(
    ("features", "targets", "message"),
    [
        ([1.0, 2.0], [1.0, 2.0], "two-dimensional"),
        ([[1.0], [2.0]], [1.0], "one value per observation"),
        ([[1.0], [np.nan]], [1.0, 2.0], "finite"),
    ],
)
def test_invalid_training_data_is_rejected(features, targets, message) -> None:
    with pytest.raises(ValueError, match=message):
        RandomForestRegressor().fit(features, targets)


def test_wrong_feature_count_at_prediction_is_rejected() -> None:
    model = RandomForestClassifier(n_estimators=2).fit([[1.0], [2.0]], [0, 1])

    with pytest.raises(ValueError, match="expected 1 features"):
        model.predict([[1.0, 2.0]])