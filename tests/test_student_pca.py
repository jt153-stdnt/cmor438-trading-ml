"""Tests for the student principal component analysis."""

import numpy as np
import pytest
from sklearn import decomposition as sk_decomposition

from dsm_project.algorithms.student.pca import PCA


def make_data(seed: int = 438) -> np.ndarray:
    """Correlated 5-column data with clearly unequal variances."""

    rng = np.random.default_rng(seed)
    return rng.normal(size=(100, 5)) @ rng.normal(size=(5, 5))


def test_points_on_a_line_have_one_component_along_the_line() -> None:
    # The points (t, 2t) lie on the direction (1, 2) / sqrt(5).
    steps = np.arange(-3.0, 4.0)
    features = np.column_stack([steps, 2.0 * steps])

    model = PCA().fit(features)

    np.testing.assert_allclose(model.components_[0], np.array([1.0, 2.0]) / np.sqrt(5))
    np.testing.assert_allclose(model.explained_variance_ratio_, [1.0, 0.0], atol=1e-12)
    # Variance along the line: sample variance of t * sqrt(5) is 4.666... * 5.
    assert model.explained_variance_[0] == pytest.approx(steps.var(ddof=1) * 5)


def test_components_are_orthonormal_and_ordered() -> None:
    model = PCA().fit(make_data())

    np.testing.assert_allclose(
        model.components_ @ model.components_.T, np.eye(5), atol=1e-12
    )
    assert np.all(np.diff(model.explained_variance_) <= 0.0)
    assert model.explained_variance_ratio_.sum() == pytest.approx(1.0)


def test_largest_loading_of_each_component_is_positive() -> None:
    model = PCA().fit(make_data())

    biggest = np.argmax(np.abs(model.components_), axis=1)
    assert np.all(model.components_[np.arange(5), biggest] > 0.0)


def test_all_components_reconstruct_the_data_exactly() -> None:
    features = make_data()

    model = PCA().fit(features)

    np.testing.assert_allclose(
        model.inverse_transform(model.transform(features)), features, atol=1e-10
    )


def test_scores_have_the_explained_variances() -> None:
    features = make_data()

    model = PCA().fit(features)
    scores = model.transform(features)

    np.testing.assert_allclose(scores.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(scores.var(axis=0, ddof=1), model.explained_variance_)


def test_fewer_components_give_the_best_low_rank_reconstruction() -> None:
    features = make_data()

    model = PCA(n_components=2).fit(features)
    reconstruction = model.inverse_transform(model.transform(features))

    # The squared reconstruction error equals the variance left out.
    left_out = PCA().fit(features).explained_variance_[2:].sum()
    error = np.sum((features - reconstruction) ** 2) / (len(features) - 1)
    assert model.transform(features).shape == (100, 2)
    assert error == pytest.approx(left_out)


def test_float_keeps_enough_components_for_the_variance_share() -> None:
    features = make_data()
    ratios = PCA().fit(features).explained_variance_ratio_

    model = PCA(n_components=0.9).fit(features)

    kept = model.n_components_
    assert ratios[:kept].sum() >= 0.9
    assert ratios[: kept - 1].sum() < 0.9


@pytest.mark.parametrize("n_components", [None, 3, 0.9])
def test_matches_sklearn(n_components) -> None:
    features = make_data()
    new_features = make_data(seed=7)

    ours = PCA(n_components=n_components).fit(features)
    trusted = sk_decomposition.PCA(n_components=n_components).fit(features)
    # Each direction is only defined up to sign, so align signs first.
    signs = np.sign(np.sum(ours.components_ * trusted.components_, axis=1))

    assert ours.n_components_ == trusted.n_components_
    np.testing.assert_allclose(
        ours.components_, trusted.components_ * signs[:, None], atol=1e-10
    )
    np.testing.assert_allclose(ours.explained_variance_, trusted.explained_variance_)
    np.testing.assert_allclose(
        ours.explained_variance_ratio_, trusted.explained_variance_ratio_
    )
    np.testing.assert_allclose(
        ours.transform(new_features),
        trusted.transform(new_features) * signs,
        atol=1e-10,
    )


def test_fit_transform_equals_fit_then_transform() -> None:
    features = make_data()

    np.testing.assert_allclose(
        PCA(n_components=2).fit_transform(features),
        PCA(n_components=2).fit(features).transform(features),
    )


def test_wide_data_keeps_at_most_n_samples_components() -> None:
    features = make_data()[:3]

    model = PCA().fit(features)

    assert model.n_components_ == 3
    assert model.components_.shape == (3, 5)


def test_use_before_fit_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        PCA().transform([[1.0, 2.0]])
    with pytest.raises(RuntimeError, match="fit must be called"):
        PCA().inverse_transform([[1.0]])


@pytest.mark.parametrize("n_components", [0, 6, 1.0, 0.0, -0.5, "all", True])
def test_invalid_n_components_is_rejected(n_components) -> None:
    with pytest.raises(ValueError, match="n_components"):
        PCA(n_components=n_components).fit(make_data())


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ([1.0, 2.0], "two-dimensional"),
        ([[1.0, 2.0]], "at least two observations"),
        ([[1.0, np.nan], [2.0, 3.0]], "finite"),
    ],
)
def test_invalid_training_data_is_rejected(features, message) -> None:
    with pytest.raises(ValueError, match=message):
        PCA().fit(features)


def test_wrong_column_counts_are_rejected() -> None:
    model = PCA(n_components=2).fit(make_data())

    with pytest.raises(ValueError, match="expected 5 features"):
        model.transform([[1.0, 2.0]])
    with pytest.raises(ValueError, match="expected 2 features"):
        model.inverse_transform([[1.0, 2.0, 3.0]])