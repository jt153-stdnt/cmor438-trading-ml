"""Time-ordered evaluation, block-bootstrap uncertainty, and threshold choice.

The template's random train/test split would let a model train on later days
and be scored on earlier ones. Daily market data is ordered and strongly
dependent, so every evaluation here fits on earlier date partitions and scores
a later one, and uncertainty is estimated by resampling whole blocks of
consecutive days.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator
from sklearn.metrics import balanced_accuracy_score, root_mean_squared_error

from dsm_project.contracts import ProjectDataset, TaskKind

PARTITION_COLUMN = "partition"
PARTITION_ORDER = ("train", "validation", "test")

Metric = Callable[[NDArray, NDArray], float]


def partition_rows(
    dataset: ProjectDataset, task_name: str, partitions: Sequence[str]
) -> tuple[pd.DataFrame, NDArray, pd.Series]:
    """Return features, targets, and identifiers for the named date partitions.

    Parameters
    ----------
    dataset : ProjectDataset
        Loaded dataset whose observations carry a ``partition`` column.
    task_name : str
        Key of a supervised task in ``dataset.tasks``.
    partitions : sequence of str
        Partitions to include, from ``("train", "validation", "test")``.

    Returns
    -------
    features : DataFrame
        The task's feature columns for the selected rows.
    targets : ndarray
        The task's target for the selected rows.
    identifiers : Series
        The identifier (date) of each selected row.

    Raises
    ------
    ValueError
        If the task is unknown or unsupervised, a partition name is invalid,
        or no rows are selected.
    """

    task = _supervised_task(dataset, task_name)
    unknown = set(partitions) - set(PARTITION_ORDER)
    if unknown or not partitions:
        raise ValueError(f"partitions must be drawn from {PARTITION_ORDER}")
    frame = dataset.observations
    selected = frame[frame[PARTITION_COLUMN].isin(partitions)]
    if selected.empty:
        raise ValueError(f"no rows in partitions {tuple(partitions)}")
    return (
        selected.loc[:, list(task.feature_columns)],
        selected[task.target_column].to_numpy(),
        selected[dataset.identifier],
    )


@dataclass(frozen=True)
class TemporalResult:
    """Predictions and a score from one fit-earlier, score-later evaluation."""

    model_name: str
    task_name: str
    fit_partitions: tuple[str, ...]
    score_partition: str
    metric_name: str
    metric_value: float
    observed: NDArray
    predictions: NDArray
    positive_scores: NDArray | None
    identifiers: pd.Series
    estimator: BaseEstimator
    fit_rows: int
    fit_seconds: float


def evaluate_temporal(
    dataset: ProjectDataset,
    task_name: str,
    estimator: BaseEstimator,
    *,
    model_name: str,
    fit_partitions: Sequence[str] = ("train",),
    score_partition: str = "validation",
) -> TemporalResult:
    """Fit on earlier date partitions and score a later one.

    Regression is scored by root mean squared error and classification by
    balanced accuracy. For classifiers with ``predict_proba``, the
    probability of the positive (second) class is kept so a decision
    threshold can be chosen later.

    Parameters
    ----------
    dataset : ProjectDataset
        Loaded dataset with a ``partition`` column.
    task_name : str
        Key of a supervised task.
    estimator : BaseEstimator
        Unfitted estimator (or pipeline); it is fitted in place.
    model_name : str
        Label for reports.
    fit_partitions : sequence of str, default=("train",)
        Partitions used for fitting.
    score_partition : str, default="validation"
        Partition used for scoring; it must come after every fit partition.

    Returns
    -------
    TemporalResult
        The score, predictions, and fitted estimator.

    Raises
    ------
    ValueError
        If the partitions are invalid or the score partition is not strictly
        later than the fit partitions.
    """

    fit_partitions = tuple(fit_partitions)
    if score_partition not in PARTITION_ORDER:
        raise ValueError(f"score_partition must be one of {PARTITION_ORDER}")
    last_fit = max(PARTITION_ORDER.index(name) for name in fit_partitions)
    if PARTITION_ORDER.index(score_partition) <= last_fit:
        raise ValueError("score_partition must come after every fit partition")

    task = _supervised_task(dataset, task_name)
    fit_x, fit_y, _ = partition_rows(dataset, task_name, fit_partitions)
    score_x, score_y, identifiers = partition_rows(
        dataset, task_name, (score_partition,)
    )

    start = time.perf_counter()
    estimator.fit(fit_x, fit_y)
    fit_seconds = time.perf_counter() - start
    predictions = np.asarray(estimator.predict(score_x))

    positive_scores = None
    if task.kind is TaskKind.REGRESSION:
        metric_name = "root_mean_squared_error"
        metric_value = float(root_mean_squared_error(score_y, predictions))
    else:
        metric_name = "balanced_accuracy"
        metric_value = float(balanced_accuracy_score(score_y, predictions))
        if hasattr(estimator, "predict_proba"):
            positive_scores = np.asarray(estimator.predict_proba(score_x))[:, 1]

    return TemporalResult(
        model_name=model_name,
        task_name=task_name,
        fit_partitions=fit_partitions,
        score_partition=score_partition,
        metric_name=metric_name,
        metric_value=metric_value,
        observed=score_y,
        predictions=predictions,
        positive_scores=positive_scores,
        identifiers=identifiers.reset_index(drop=True),
        estimator=estimator,
        fit_rows=len(fit_x),
        fit_seconds=fit_seconds,
    )


def block_bootstrap_interval(
    observed: ArrayLike,
    predicted: ArrayLike,
    metric: Metric,
    *,
    block_length: int = 63,
    n_resamples: int = 1000,
    confidence: float = 0.9,
    random_state: int | None = None,
) -> tuple[float, float, float]:
    """Estimate a metric and a moving-block bootstrap percentile interval.

    Consecutive days share information (a 21-day forward target overlaps on
    neighboring days), so resampling single days would understate the
    uncertainty. Each resample instead concatenates randomly chosen runs of
    ``block_length`` consecutive days until it has as many rows as the data,
    then recomputes the metric.

    Parameters
    ----------
    observed, predicted : array-like of shape (n_samples,)
        Time-ordered observed values and predictions (or labels).
    metric : callable
        ``metric(observed, predicted) -> float``.
    block_length : int, default=63
        Days per block (63 is about one quarter).
    n_resamples : int, default=1000
        Number of bootstrap resamples.
    confidence : float, default=0.9
        Coverage of the percentile interval.
    random_state : int or None, default=None
        Seed for the block draws.

    Returns
    -------
    estimate, low, high : float
        The metric on the full data and the interval bounds.

    Raises
    ------
    ValueError
        If the inputs are misaligned or a setting is invalid.
    """

    observed_array = np.asarray(observed)
    predicted_array = np.asarray(predicted)
    count = observed_array.shape[0]
    _check_bootstrap_inputs(
        observed_array, predicted_array, block_length, n_resamples, confidence
    )

    values = np.array(
        [
            metric(observed_array[rows], predicted_array[rows])
            for rows in _block_resamples(count, block_length, n_resamples, random_state)
        ]
    )

    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(values, [tail, 1.0 - tail])
    return float(metric(observed_array, predicted_array)), float(low), float(high)


def paired_block_bootstrap_difference(
    observed: ArrayLike,
    predicted_a: ArrayLike,
    predicted_b: ArrayLike,
    metric: Metric,
    *,
    block_length: int = 63,
    n_resamples: int = 1000,
    confidence: float = 0.9,
    random_state: int | None = None,
) -> tuple[float, float, float]:
    """Interval for ``metric(a) - metric(b)`` with both scored on the same blocks.

    Comparing two separate intervals ignores that both models face the same
    hard and easy days. Resampling the same blocks for both models and taking
    the difference each time gives a much sharper comparison. For an error
    metric, an interval entirely below zero means model ``a`` is better.

    Parameters
    ----------
    observed : array-like of shape (n_samples,)
        Time-ordered observed values.
    predicted_a, predicted_b : array-like of shape (n_samples,)
        Predictions of the two models being compared.
    metric : callable
        ``metric(observed, predicted) -> float``.
    block_length, n_resamples, confidence, random_state
        As in :func:`block_bootstrap_interval`.

    Returns
    -------
    difference, low, high : float
        ``metric(a) - metric(b)`` on the full data and the interval bounds.

    Raises
    ------
    ValueError
        If the inputs are misaligned or a setting is invalid.
    """

    observed_array = np.asarray(observed)
    first = np.asarray(predicted_a)
    second = np.asarray(predicted_b)
    if second.shape != first.shape:
        raise ValueError("predicted_a and predicted_b must be the same length")
    _check_bootstrap_inputs(
        observed_array, first, block_length, n_resamples, confidence
    )

    values = np.array(
        [
            metric(observed_array[rows], first[rows])
            - metric(observed_array[rows], second[rows])
            for rows in _block_resamples(
                observed_array.shape[0], block_length, n_resamples, random_state
            )
        ]
    )
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(values, [tail, 1.0 - tail])
    difference = metric(observed_array, first) - metric(observed_array, second)
    return float(difference), float(low), float(high)


def choose_threshold(
    observed: ArrayLike,
    positive_scores: ArrayLike,
    *,
    metric: Metric = balanced_accuracy_score,
) -> tuple[float, float]:
    """Pick the probability cut-off that maximizes a metric.

    Every distinct score is tried as a cut-off (predict positive when the
    score is at least the cut-off). Choose the threshold on validation data
    and then apply it, unchanged, to the test data.

    Parameters
    ----------
    observed : array-like of shape (n_samples,)
        True 0/1 labels.
    positive_scores : array-like of shape (n_samples,)
        Predicted probability (or score) of the positive class.
    metric : callable, default=balanced_accuracy_score
        ``metric(observed, predicted_labels) -> float`` to maximize.

    Returns
    -------
    threshold, best_value : float
        The chosen cut-off (the smallest one reaching the best value) and
        the metric it achieves.

    Raises
    ------
    ValueError
        If the inputs are misaligned or the labels are not 0/1.
    """

    labels = np.asarray(observed)
    scores = np.asarray(positive_scores, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or labels.size == 0:
        raise ValueError("observed and positive_scores must be 1-D and the same length")
    if not set(np.unique(labels)) <= {0, 1}:
        raise ValueError("observed labels must be 0 or 1")

    best_threshold, best_value = 0.5, -np.inf
    for candidate in np.unique(scores):
        value = float(metric(labels, (scores >= candidate).astype(int)))
        if value > best_value:
            best_threshold, best_value = float(candidate), value
    return best_threshold, best_value


def _check_bootstrap_inputs(
    observed: NDArray,
    predicted: NDArray,
    block_length: int,
    n_resamples: int,
    confidence: float,
) -> None:
    count = observed.shape[0]
    if observed.ndim != 1 or predicted.shape != observed.shape:
        raise ValueError("observed and predicted must be 1-D and the same length")
    if not isinstance(block_length, int) or not 1 <= block_length <= count:
        raise ValueError("block_length must be an integer between 1 and n_samples")
    if not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")


def _block_resamples(
    count: int, block_length: int, n_resamples: int, random_state: int | None
):
    """Yield row indices for each moving-block bootstrap resample."""

    rng = np.random.default_rng(random_state)
    blocks_needed = -(-count // block_length)  # ceiling division
    offsets = np.arange(block_length)
    for _ in range(n_resamples):
        starts = rng.integers(0, count - block_length + 1, size=blocks_needed)
        yield (starts[:, None] + offsets[None, :]).ravel()[:count]


def _supervised_task(dataset: ProjectDataset, task_name: str):
    try:
        task = dataset.tasks[task_name]
    except KeyError as error:
        raise ValueError(f"Unknown task: {task_name}") from error
    if task.kind is TaskKind.UNSUPERVISED or task.target_column is None:
        raise ValueError("temporal evaluation needs a supervised task")
    return task
