"""Tests for the student DBSCAN clustering."""

import numpy as np
import pytest
from sklearn import cluster as sk_cluster

from dsm_project.algorithms.student.dbscan import DBSCAN


def make_data(seed: int = 438) -> np.ndarray:
    """Two dense groups of 60 points plus 30 scattered points."""

    rng = np.random.default_rng(seed)
    dense = [center + 0.3 * rng.normal(size=(60, 2)) for center in ([0, 0], [4, 4])]
    scattered = rng.uniform(-3.0, 7.0, size=(30, 2))
    return np.vstack([*dense, scattered])


def test_hand_computed_two_clusters_and_an_outlier() -> None:
    features = np.array([[0.0], [0.5], [1.0], [10.0], [10.5], [11.0], [50.0]])

    model = DBSCAN(eps=0.6, min_samples=2).fit(features)

    # 0, 0.5, 1 chain together; 10, 10.5, 11 chain together; 50 is alone.
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1, 1, 1, -1])
    assert model.n_clusters_ == 2
    np.testing.assert_array_equal(model.core_sample_indices_, [0, 1, 2, 3, 4, 5])


def test_border_point_joins_a_cluster_but_is_not_core() -> None:
    # With min_samples=3, 0.5 is core (neighbors 0, 0.5, 1); 0 and 1 have only
    # two neighbors each, so they are border points of that cluster.
    features = np.array([[0.0], [0.5], [1.0], [5.0]])

    model = DBSCAN(eps=0.5, min_samples=3).fit(features)

    np.testing.assert_array_equal(model.labels_, [0, 0, 0, -1])
    np.testing.assert_array_equal(model.core_sample_indices_, [1])
    np.testing.assert_allclose(model.components_, [[0.5]])


def test_neighborhood_includes_the_point_itself() -> None:
    features = np.array([[0.0], [100.0]])

    model = DBSCAN(eps=1.0, min_samples=1).fit(features)

    # With min_samples=1 every row is core on its own, so nothing is noise.
    np.testing.assert_array_equal(model.labels_, [0, 1])


def test_tiny_eps_makes_everything_noise_and_huge_eps_one_cluster() -> None:
    features = make_data()

    tiny = DBSCAN(eps=1e-6, min_samples=2).fit(features)
    huge = DBSCAN(eps=100.0, min_samples=2).fit(features)

    assert np.all(tiny.labels_ == -1)
    assert tiny.n_clusters_ == 0
    assert np.all(huge.labels_ == 0)


@pytest.mark.parametrize(
    ("eps", "min_samples"), [(0.3, 5), (0.5, 5), (0.8, 10), (1.5, 3)]
)
def test_matches_sklearn_exactly(eps, min_samples) -> None:
    features = make_data()

    ours = DBSCAN(eps=eps, min_samples=min_samples).fit(features)
    trusted = sk_cluster.DBSCAN(eps=eps, min_samples=min_samples).fit(features)

    np.testing.assert_array_equal(ours.labels_, trusted.labels_)
    np.testing.assert_array_equal(
        ours.core_sample_indices_, trusted.core_sample_indices_
    )
    np.testing.assert_allclose(ours.components_, trusted.components_)


def test_finds_the_dense_groups_and_flags_scattered_points() -> None:
    features = make_data()

    model = DBSCAN(eps=0.5, min_samples=5).fit(features)

    first, second = model.labels_[:60], model.labels_[60:120]
    assert model.n_clusters_ == 2
    # Nearly every point of each dense group lands in that group's cluster.
    assert np.mean(first == 0) > 0.95
    assert np.mean(second == 1) > 0.95
    assert np.mean(model.labels_[120:] == -1) > 0.8


def test_blocks_give_the_same_answer_as_one_pass() -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(700, 2))  # more rows than one block

    ours = DBSCAN(eps=0.2, min_samples=4).fit(features)
    trusted = sk_cluster.DBSCAN(eps=0.2, min_samples=4).fit(features)

    np.testing.assert_array_equal(ours.labels_, trusted.labels_)


def test_fit_predict_returns_the_labels() -> None:
    features = make_data()

    model = DBSCAN(eps=0.5)

    np.testing.assert_array_equal(model.fit_predict(features), model.labels_)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"eps": 0.0}, "eps"),
        ({"eps": -1.0}, "eps"),
        ({"eps": np.inf}, "eps"),
        ({"min_samples": 0}, "min_samples"),
        ({"min_samples": 2.5}, "min_samples"),
    ],
)
def test_invalid_parameters_are_rejected(parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        DBSCAN(**parameters).fit(make_data())


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ([1.0, 2.0], "two-dimensional"),
        ([[1.0], [np.nan]], "finite"),
    ],
)
def test_invalid_data_is_rejected(features, message) -> None:
    with pytest.raises(ValueError, match=message):
        DBSCAN().fit(features)


def test_has_no_fitted_state_before_fit() -> None:
    model = DBSCAN()

    assert not hasattr(model, "labels_")
    assert not hasattr(model, "core_sample_indices_")