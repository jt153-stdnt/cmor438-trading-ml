"""Tests for the student k-nearest-neighbor regressor and classifier."""

import numpy as np
import pytest
from sklearn import neighbors as sk_neighbors
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.knn import (
    KNeighborsClassifier,
    KNeighborsRegressor,
)


def make_data(seed: int = 438) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features on different scales, a continuous target, and 3 classes."""

    rng = np.random.default_rng(seed)
    features = np.column_stack(
        [rng.normal(100.0, 30.0, 150), rng.normal(4.0, 2.0, 150)]
    )
    targets = 0.1 * features[:, 0] + features[:, 1] ** 2 + rng.normal(0, 0.5, 150)
    labels = np.digitize(targets, np.quantile(targets, [1 / 3, 2 / 3]))
    return features, targets, labels


def test_regressor_averages_hand_computed_neighbors() -> None:
    features = np.array([[0.0], [1.0], [2.0], [10.0]])
    targets = np.array([0.0, 1.0, 2.0, 10.0])

    model = KNeighborsRegressor(n_neighbors=2).fit(features, targets)

    # The two closest training points to 0.4 are 0 and 1, so the answer is 0.5.
    assert model.predict([[0.4]])[0] == pytest.approx(0.5)


def test_one_neighbor_reproduces_training_targets() -> None:
    features, targets, labels = make_data()

    regressor = KNeighborsRegressor(n_neighbors=1).fit(features, targets)
    classifier = KNeighborsClassifier(n_neighbors=1).fit(features, labels)

    np.testing.assert_allclose(regressor.predict(features), targets)
    np.testing.assert_array_equal(classifier.predict(features), labels)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_regressor_matches_sklearn(weights) -> None:
    features, targets, _ = make_data()
    queries = features[:40] + 0.3
    scaler = StandardScaler().fit(features)

    ours = KNeighborsRegressor(n_neighbors=7, weights=weights).fit(features, targets)
    trusted = sk_neighbors.KNeighborsRegressor(
        n_neighbors=7, weights=weights, algorithm="brute"
    ).fit(scaler.transform(features), targets)

    np.testing.assert_allclose(
        ours.predict(queries), trusted.predict(scaler.transform(queries))
    )


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_classifier_matches_sklearn(weights) -> None:
    features, _, labels = make_data()
    queries = features[:40] + 0.3
    scaler = StandardScaler().fit(features)

    ours = KNeighborsClassifier(n_neighbors=7, weights=weights).fit(features, labels)
    trusted = sk_neighbors.KNeighborsClassifier(
        n_neighbors=7, weights=weights, algorithm="brute"
    ).fit(scaler.transform(features), labels)

    np.testing.assert_allclose(
        ours.predict_proba(queries), trusted.predict_proba(scaler.transform(queries))
    )


def test_classifier_probability_contract() -> None:
    features, _, labels = make_data()

    probabilities = (
        KNeighborsClassifier(n_neighbors=5)
        .fit(features, labels)
        .predict_proba(features)
    )

    assert probabilities.shape == (len(labels), 3)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_tied_vote_goes_to_the_first_class() -> None:
    features = np.array([[0.0], [2.0]])

    model = KNeighborsClassifier(n_neighbors=2).fit(features, ["calm", "high"])

    assert model.predict([[1.0]])[0] == "calm"


def test_distance_weighting_returns_an_exact_match() -> None:
    features = np.array([[0.0], [1.0], [2.0]])

    model = KNeighborsRegressor(n_neighbors=3, weights="distance")
    model.fit(features, [5.0, 6.0, 7.0])

    assert model.predict([[1.0]])[0] == pytest.approx(6.0)


def test_predictions_are_deterministic() -> None:
    features, targets, _ = make_data()

    first = KNeighborsRegressor(n_neighbors=5).fit(features, targets).predict(features)
    second = KNeighborsRegressor(n_neighbors=5).fit(features, targets).predict(features)

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("estimator", [KNeighborsRegressor, KNeighborsClassifier])
def test_predict_before_fit_is_rejected(estimator) -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        estimator().predict([[1.0]])


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"n_neighbors": 0}, "positive integer"),
        ({"n_neighbors": 2.5}, "positive integer"),
        ({"n_neighbors": 5}, "cannot exceed"),
        ({"weights": "nearest"}, "uniform"),
    ],
)
def test_invalid_parameters_are_rejected(parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        KNeighborsRegressor(**parameters).fit([[1.0], [2.0]], [1.0, 2.0])


@pytest.mark.parametrize(
    ("features", "targets", "message"),
    [
        ([1.0, 2.0], [1.0, 2.0], "two-dimensional"),
        ([[1.0], [2.0]], [1.0], "one value per observation"),
        ([[1.0], [np.nan]], [1.0, 2.0], "finite"),
        ([[1.0], [2.0]], [1.0, np.nan], "finite"),
    ],
)
def test_invalid_training_data_is_rejected(features, targets, message) -> None:
    with pytest.raises(ValueError, match=message):
        KNeighborsRegressor(n_neighbors=1).fit(features, targets)


def test_wrong_feature_count_at_prediction_is_rejected() -> None:
    model = KNeighborsClassifier(n_neighbors=1).fit([[1.0], [2.0]], [0, 1])

    with pytest.raises(ValueError, match="expected 1 features"):
        model.predict([[1.0, 2.0]])