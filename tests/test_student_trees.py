"""Tests for the student CART decision trees."""

import numpy as np
import pytest
from sklearn import tree as sk_tree

from dsm_project.algorithms.student.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)


def make_data(seed: int = 438) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Continuous features, a nonlinear target, and 3 classes."""

    rng = np.random.default_rng(seed)
    features = rng.normal(size=(200, 3)) * [30.0, 2.0, 1.0] + [100.0, 4.0, 0.0]
    targets = np.where(features[:, 1] > 4.0, 0.2 * features[:, 0], -features[:, 2])
    targets = targets + rng.normal(0.0, 0.3, 200)
    labels = np.digitize(targets, np.quantile(targets, [1 / 3, 2 / 3]))
    return features, targets, labels


def test_regressor_finds_the_hand_computed_split() -> None:
    features = np.array([[1.0], [2.0], [3.0], [4.0]])
    targets = np.array([1.0, 1.0, 5.0, 5.0])

    model = DecisionTreeRegressor(max_depth=1).fit(features, targets)

    # Splitting between 2 and 3 leaves two pure groups, so t = 2.5.
    assert model.threshold_[0] == pytest.approx(2.5)
    np.testing.assert_allclose(model.predict(features), targets)


def test_classifier_splits_on_the_informative_feature() -> None:
    features = np.array([[5.0, 0.0], [1.0, 0.0], [5.0, 1.0], [1.0, 1.0]])
    labels = np.array(["calm", "calm", "high", "high"])

    model = DecisionTreeClassifier(max_depth=1).fit(features, labels)

    assert model.feature_[0] == 1
    np.testing.assert_array_equal(model.predict(features), labels)


def test_pure_node_is_not_split() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [2.0], [3.0]], [0, 0, 0])

    assert model.get_n_leaves() == 1


def test_depth_zero_predicts_the_mean_and_the_majority() -> None:
    features, targets, labels = make_data()

    regressor = DecisionTreeRegressor(max_depth=0).fit(features, targets)
    classifier = DecisionTreeClassifier(max_depth=0).fit(features, labels)

    np.testing.assert_allclose(regressor.predict(features), targets.mean())
    majority = np.bincount(labels).argmax()
    assert (classifier.predict(features) == majority).all()


@pytest.mark.parametrize(
    "settings",
    [{"max_depth": 3}, {"min_samples_leaf": 5}, {"min_samples_split": 20}],
)
def test_regressor_matches_sklearn(settings) -> None:
    features, targets, _ = make_data()
    queries = make_data(seed=7)[0]

    ours = DecisionTreeRegressor(**settings).fit(features, targets)
    trusted = sk_tree.DecisionTreeRegressor(random_state=0, **settings)
    trusted.fit(features, targets)

    np.testing.assert_allclose(ours.predict(queries), trusted.predict(queries))
    assert ours.get_n_leaves() == trusted.get_n_leaves()
    assert ours.get_depth() == trusted.get_depth()


@pytest.mark.parametrize("settings", [{"max_depth": 3}, {"min_samples_leaf": 5}])
def test_classifier_matches_sklearn(settings) -> None:
    features, _, labels = make_data()
    queries = make_data(seed=7)[0]

    ours = DecisionTreeClassifier(**settings).fit(features, labels)
    trusted = sk_tree.DecisionTreeClassifier(random_state=0, **settings)
    trusted.fit(features, labels)

    np.testing.assert_allclose(
        ours.predict_proba(queries), trusted.predict_proba(queries)
    )
    assert ours.get_n_leaves() == trusted.get_n_leaves()


def test_fully_grown_tree_matches_sklearn_on_training_data() -> None:
    # Deep nodes with 2-3 rows have tied splits that sklearn breaks at random,
    # so only the size and the (perfect) training fit are uniquely defined.
    features, targets, _ = make_data()

    ours = DecisionTreeRegressor().fit(features, targets)
    trusted = sk_tree.DecisionTreeRegressor(random_state=0).fit(features, targets)

    np.testing.assert_allclose(ours.predict(features), trusted.predict(features))
    assert ours.get_n_leaves() == trusted.get_n_leaves()
    assert ours.get_depth() == trusted.get_depth()


def test_limits_are_respected() -> None:
    features, targets, _ = make_data()

    model = DecisionTreeRegressor(max_depth=4, min_samples_leaf=7)
    model.fit(features, targets)
    leaves = model.feature_ == -1

    assert model.get_depth() <= 4
    assert model.n_node_samples_[leaves].min() >= 7


def test_feature_importances_favor_the_informative_feature() -> None:
    features, _, _ = make_data()
    targets = 3.0 * (features[:, 1] > 4.0)

    model = DecisionTreeRegressor().fit(features, targets)

    assert model.feature_importances_.sum() == pytest.approx(1.0)
    assert np.argmax(model.feature_importances_) == 1


def test_probability_contract() -> None:
    features, _, labels = make_data()

    probabilities = (
        DecisionTreeClassifier(max_depth=3)
        .fit(features, labels)
        .predict_proba(features)
    )

    assert probabilities.shape == (len(labels), 3)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_random_state_makes_feature_sampling_reproducible() -> None:
    features, targets, _ = make_data()

    first = DecisionTreeRegressor(max_features=1, random_state=3).fit(features, targets)
    second = DecisionTreeRegressor(max_features=1, random_state=3).fit(
        features, targets
    )

    np.testing.assert_array_equal(first.feature_, second.feature_)
    np.testing.assert_array_equal(first.predict(features), second.predict(features))


@pytest.mark.parametrize("estimator", [DecisionTreeRegressor, DecisionTreeClassifier])
def test_use_before_fit_is_rejected(estimator) -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        estimator().predict([[1.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        estimator().get_depth()


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"max_depth": -1}, "max_depth"),
        ({"min_samples_split": 1}, "min_samples_split"),
        ({"min_samples_leaf": 0}, "min_samples_leaf"),
        ({"max_features": 0}, "max_features"),
        ({"max_features": 5}, "max_features"),
        ({"max_features": 1.5}, "max_features"),
        ({"max_features": "log2"}, "max_features"),
    ],
)
def test_invalid_parameters_are_rejected(parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        DecisionTreeRegressor(**parameters).fit([[1.0], [2.0]], [1.0, 2.0])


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
        DecisionTreeRegressor().fit(features, targets)


def test_wrong_feature_count_at_prediction_is_rejected() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [2.0]], [0, 1])

    with pytest.raises(ValueError, match="expected 1 features"):
        model.predict([[1.0, 2.0]])