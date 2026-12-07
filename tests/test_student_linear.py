"""Tests for the gradient-descent linear regression."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.linear import GradientDescentLinearRegression


def make_regression_data(seed: int = 438) -> tuple[np.ndarray, np.ndarray]:
    """Three features on very different scales with a known linear rule."""

    rng = np.random.default_rng(seed)
    features = np.column_stack(
        [
            rng.normal(100.0, 30.0, 200),  # like volatility in bp
            rng.normal(4.0, 2.0, 200),  # like a yield in percent
            rng.normal(0.0, 1.0, 200),
        ]
    )
    targets = 0.5 * features[:, 0] - 3.0 * features[:, 1] + 2.0 * features[:, 2] + 7.0
    return features, targets + rng.normal(0.0, 0.1, 200)


def test_recovers_an_exact_line() -> None:
    features = np.linspace(-1.0, 1.0, 50).reshape(-1, 1)
    targets = 3.0 * features[:, 0] + 2.0

    model = GradientDescentLinearRegression(tolerance=1e-10).fit(features, targets)

    assert model.coef_[0] == pytest.approx(3.0, abs=1e-6)
    assert model.intercept_ == pytest.approx(2.0, abs=1e-6)
    assert model.converged_


def test_matches_sklearn_least_squares_on_unscaled_features() -> None:
    features, targets = make_regression_data()

    ours = GradientDescentLinearRegression(tolerance=1e-10).fit(features, targets)
    trusted = LinearRegression().fit(features, targets)

    np.testing.assert_allclose(ours.coef_, trusted.coef_, rtol=1e-5)
    assert ours.intercept_ == pytest.approx(trusted.intercept_, rel=1e-5)


def test_l2_penalty_matches_sklearn_ridge_on_standardized_features() -> None:
    features, targets = make_regression_data()
    penalty = 0.5
    standardized = StandardScaler().fit_transform(features)

    ours = GradientDescentLinearRegression(l2_penalty=penalty, tolerance=1e-10)
    ours.fit(features, targets)
    # Our loss averages over n; sklearn's Ridge sums, so its alpha is n times ours.
    trusted = Ridge(alpha=penalty * len(targets)).fit(standardized, targets)

    np.testing.assert_allclose(
        ours.predict(features), trusted.predict(standardized), rtol=1e-5
    )


def test_loss_never_increases() -> None:
    features, targets = make_regression_data()

    model = GradientDescentLinearRegression().fit(features, targets)

    assert np.all(np.diff(model.loss_history_) <= 1e-12)


def test_prediction_shape_and_determinism() -> None:
    features, targets = make_regression_data()

    first = GradientDescentLinearRegression().fit(features, targets)
    second = GradientDescentLinearRegression().fit(features, targets)

    assert first.predict(features).shape == (len(targets),)
    np.testing.assert_array_equal(first.coef_, second.coef_)


def test_constant_feature_does_not_break_fitting() -> None:
    features = np.column_stack([np.linspace(0.0, 1.0, 30), np.ones(30)])
    targets = 4.0 * features[:, 0] + 1.0

    model = GradientDescentLinearRegression(tolerance=1e-10).fit(features, targets)

    np.testing.assert_allclose(model.predict(features), targets, atol=1e-6)


def test_predict_before_fit_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        GradientDescentLinearRegression().predict([[1.0]])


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
        GradientDescentLinearRegression().fit(features, targets)


@pytest.mark.parametrize(
    "parameters",
    [
        {"learning_rate": 0.0},
        {"max_iterations": 0},
        {"tolerance": -1.0},
        {"l2_penalty": -0.1},
    ],
)
def test_invalid_parameters_are_rejected(parameters) -> None:
    with pytest.raises(ValueError):
        GradientDescentLinearRegression(**parameters).fit([[1.0], [2.0]], [1.0, 2.0])


def test_wrong_feature_count_at_prediction_is_rejected() -> None:
    model = GradientDescentLinearRegression().fit([[1.0], [2.0]], [1.0, 2.0])

    with pytest.raises(ValueError, match="expected 1 features"):
        model.predict([[1.0, 2.0]])