"""Tests for the student k-means clustering."""

import numpy as np
import pytest
from sklearn import cluster as sk_cluster

from dsm_project.algorithms.student.kmeans import KMeans


def make_blobs(seed: int = 438) -> np.ndarray:
    """Three well-separated groups of 50 points in 2-D."""

    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
    return np.vstack([center + rng.normal(size=(50, 2)) for center in centers])


def test_hand_computed_two_clusters() -> None:
    features = np.array([[0.0], [1.0], [10.0], [11.0]])

    model = KMeans(n_clusters=2, random_state=0).fit(features)

    # Centers are the group means 0.5 and 10.5; each point is 0.5 away,
    # so the inertia is 4 * 0.5**2 = 1.
    np.testing.assert_allclose(np.sort(model.cluster_centers_[:, 0]), [0.5, 10.5])
    assert model.inertia_ == pytest.approx(1.0)
    assert model.labels_[0] == model.labels_[1] != model.labels_[2] == model.labels_[3]


def test_result_is_a_fixed_point_of_lloyds_steps() -> None:
    features = make_blobs()

    model = KMeans(n_clusters=3, random_state=0).fit(features)

    # Every row is labeled with its nearest center...
    np.testing.assert_array_equal(model.predict(features), model.labels_)
    # ...and every center is the mean of its rows.
    for cluster in range(3):
        np.testing.assert_allclose(
            model.cluster_centers_[cluster],
            features[model.labels_ == cluster].mean(axis=0),
        )


def test_inertia_matches_its_definition() -> None:
    features = make_blobs()

    model = KMeans(n_clusters=3, random_state=0).fit(features)
    by_hand = np.sum((features - model.cluster_centers_[model.labels_]) ** 2)

    assert model.inertia_ == pytest.approx(by_hand)


def test_separated_blobs_are_recovered_like_sklearn() -> None:
    features = make_blobs()

    ours = KMeans(n_clusters=3, random_state=0).fit(features)
    trusted = sk_cluster.KMeans(n_clusters=3, n_init=10, random_state=0).fit(features)

    assert ours.inertia_ == pytest.approx(trusted.inertia_, rel=1e-6)
    # Cluster numbers are arbitrary, so compare the groupings, not the numbers.
    for cluster in range(3):
        members = ours.labels_ == cluster
        assert len(set(trusted.labels_[members])) == 1
    np.testing.assert_allclose(
        np.sort(ours.cluster_centers_, axis=0),
        np.sort(trusted.cluster_centers_, axis=0),
    )


def test_more_restarts_never_give_higher_inertia() -> None:
    features = make_blobs()

    one_start = KMeans(n_clusters=5, n_init=1, random_state=0).fit(features)
    many_starts = KMeans(n_clusters=5, n_init=20, random_state=0).fit(features)

    assert many_starts.inertia_ <= one_start.inertia_ + 1e-9


def test_inertia_falls_as_clusters_are_added() -> None:
    features = make_blobs()

    inertias = [
        KMeans(n_clusters=k, random_state=0).fit(features).inertia_ for k in range(1, 6)
    ]

    assert np.all(np.diff(inertias) < 0.0)


def test_random_state_makes_results_reproducible() -> None:
    features = make_blobs()

    first = KMeans(n_clusters=4, n_init=1, random_state=3).fit(features)
    second = KMeans(n_clusters=4, n_init=1, random_state=3).fit(features)

    np.testing.assert_array_equal(first.cluster_centers_, second.cluster_centers_)
    np.testing.assert_array_equal(first.labels_, second.labels_)


def test_fit_predict_returns_the_training_labels() -> None:
    features = make_blobs()

    model = KMeans(n_clusters=3, random_state=0)

    np.testing.assert_array_equal(model.fit_predict(features), model.labels_)


def test_duplicate_points_are_handled() -> None:
    features = np.array([[1.0, 1.0]] * 5 + [[2.0, 2.0]])

    model = KMeans(n_clusters=3, random_state=0).fit(features)

    assert model.cluster_centers_.shape == (3, 2)
    assert np.all(np.isfinite(model.cluster_centers_))
    assert model.inertia_ == pytest.approx(0.0)


def test_use_before_fit_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        KMeans().predict([[1.0, 2.0]])


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"n_clusters": 0}, "n_clusters"),
        ({"n_clusters": 2.5}, "n_clusters"),
        ({"n_init": 0}, "n_init"),
        ({"max_iter": 0}, "max_iter"),
        ({"tolerance": -1.0}, "tolerance"),
        ({"tolerance": np.nan}, "tolerance"),
    ],
)
def test_invalid_parameters_are_rejected(parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        KMeans(**parameters).fit(make_blobs())


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ([1.0, 2.0], "two-dimensional"),
        ([[1.0], [np.nan], [2.0]], "finite"),
        ([[1.0], [2.0]], "at least n_clusters=3"),
    ],
)
def test_invalid_training_data_is_rejected(features, message) -> None:
    with pytest.raises(ValueError, match=message):
        KMeans(n_clusters=3).fit(features)


def test_wrong_feature_count_at_prediction_is_rejected() -> None:
    model = KMeans(n_clusters=3, random_state=0).fit(make_blobs())

    with pytest.raises(ValueError, match="expected 2 features"):
        model.predict([[1.0, 2.0, 3.0]])