"""Tests for time-ordered evaluation, block bootstrap, and threshold choice."""

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, root_mean_squared_error

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.evaluation import (
    block_bootstrap_interval,
    choose_threshold,
    evaluate_temporal,
    paired_block_bootstrap_difference,
    partition_rows,
)


@pytest.fixture(scope="module")
def dataset():
    return load_project_dataset(load_config("configs/treasury_fixture.toml"))


def test_partition_rows_respect_date_order(dataset) -> None:
    _, _, train_dates = partition_rows(dataset, "regression", ("train",))
    _, _, validation_dates = partition_rows(dataset, "regression", ("validation",))
    _, _, test_dates = partition_rows(dataset, "regression", ("test",))

    assert train_dates.max() < validation_dates.min()
    assert validation_dates.max() < test_dates.min()


def test_evaluation_fits_only_on_earlier_rows(dataset) -> None:
    train_x, train_y, _ = partition_rows(dataset, "regression", ("train",))

    result = evaluate_temporal(
        dataset, "regression", DummyRegressor(), model_name="mean"
    )

    # A mean predictor fitted on training rows predicts the training mean.
    assert result.fit_rows == len(train_x)
    np.testing.assert_allclose(result.predictions, train_y.mean())
    assert result.metric_value == pytest.approx(
        root_mean_squared_error(result.observed, result.predictions)
    )


def test_classification_keeps_positive_probabilities(dataset) -> None:
    result = evaluate_temporal(
        dataset, "classification", LogisticRegression(), model_name="logistic"
    )

    assert result.metric_name == "balanced_accuracy"
    assert result.metric_value == pytest.approx(
        balanced_accuracy_score(result.observed, result.predictions)
    )
    assert result.positive_scores.shape == result.observed.shape
    assert np.all((result.positive_scores >= 0) & (result.positive_scores <= 1))


@pytest.mark.parametrize(
    ("fit_partitions", "score_partition"),
    [(("train",), "train"), (("validation",), "train"), (("train",), "holdout")],
)
def test_scoring_earlier_or_unknown_partitions_is_rejected(
    dataset, fit_partitions, score_partition
) -> None:
    with pytest.raises(ValueError):
        evaluate_temporal(
            dataset,
            "regression",
            DummyRegressor(),
            model_name="mean",
            fit_partitions=fit_partitions,
            score_partition=score_partition,
        )


def test_unsupervised_task_is_rejected(dataset) -> None:
    with pytest.raises(ValueError, match="supervised"):
        partition_rows(dataset, "unsupervised", ("train",))


def test_bootstrap_of_constant_errors_has_zero_width() -> None:
    observed = np.arange(100.0)

    estimate, low, high = block_bootstrap_interval(
        observed,
        observed + 2.0,
        root_mean_squared_error,
        block_length=10,
        random_state=0,
    )

    assert estimate == low == high == pytest.approx(2.0)


def test_bootstrap_interval_contains_the_estimate_and_is_reproducible() -> None:
    rng = np.random.default_rng(0)
    observed = rng.normal(size=300)
    predicted = observed + rng.normal(size=300)

    first = block_bootstrap_interval(
        observed, predicted, root_mean_squared_error, block_length=20, random_state=5
    )
    second = block_bootstrap_interval(
        observed, predicted, root_mean_squared_error, block_length=20, random_state=5
    )

    assert first == second
    estimate, low, high = first
    assert low < estimate < high


def test_longer_blocks_widen_the_interval_for_dependent_errors() -> None:
    # Errors that persist for 50 days: day-level resampling understates spread.
    rng = np.random.default_rng(1)
    errors = np.repeat(rng.normal(size=20), 50)
    observed = np.zeros(1000)

    _, low_day, high_day = block_bootstrap_interval(
        observed, errors, root_mean_squared_error, block_length=1, random_state=0
    )
    _, low_block, high_block = block_bootstrap_interval(
        observed, errors, root_mean_squared_error, block_length=50, random_state=0
    )

    assert high_block - low_block > 2 * (high_day - low_day)


@pytest.mark.parametrize(
    "settings",
    [
        {"block_length": 0},
        {"block_length": 101},
        {"n_resamples": 0},
        {"confidence": 1.0},
    ],
)
def test_invalid_bootstrap_settings_are_rejected(settings) -> None:
    values = np.arange(100.0)
    with pytest.raises(ValueError):
        block_bootstrap_interval(values, values, root_mean_squared_error, **settings)


def test_paired_difference_of_identical_models_is_exactly_zero() -> None:
    rng = np.random.default_rng(2)
    observed = rng.normal(size=200)
    predicted = observed + rng.normal(size=200)

    result = paired_block_bootstrap_difference(
        observed, predicted, predicted, root_mean_squared_error, block_length=20
    )

    assert result == (0.0, 0.0, 0.0)


def test_paired_difference_detects_a_uniformly_better_model() -> None:
    rng = np.random.default_rng(3)
    observed = rng.normal(size=300)
    noise = rng.normal(size=300)

    difference, low, high = paired_block_bootstrap_difference(
        observed,
        observed + 0.5 * noise,
        observed + noise,
        root_mean_squared_error,
        block_length=20,
        random_state=0,
    )

    # Model a has half the error of model b on every day.
    assert difference == pytest.approx(
        -0.5 * root_mean_squared_error(observed, observed + noise)
    )
    assert low <= difference <= high < 0.0


def test_paired_difference_rejects_misaligned_predictions() -> None:
    values = np.arange(100.0)
    with pytest.raises(ValueError, match="same length"):
        paired_block_bootstrap_difference(
            values, values, values[:50], root_mean_squared_error
        )


def test_threshold_separates_perfectly_ranked_scores() -> None:
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.05, 0.10, 0.20, 0.30, 0.40])

    threshold, value = choose_threshold(labels, scores)

    # The default 0.5 cut-off would flag nobody; the chosen one is exact.
    assert threshold == pytest.approx(0.30)
    assert value == pytest.approx(1.0)


def test_threshold_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        choose_threshold([0, 2], [0.1, 0.9])
    with pytest.raises(ValueError, match="same length"):
        choose_threshold([0, 1], [0.1])
