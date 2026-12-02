"""Contracts for time-ordered splits and the training-only label."""

import pandas as pd
import pytest

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.splits import add_high_vol_label, assign_partitions

GAP = 21


def make_dates(n_days: int = 300) -> pd.Series:
    """Business days from 2000-01-03, as a plain Series."""

    return pd.Series(pd.bdate_range("2000-01-03", periods=n_days))


def test_partitions_are_in_time_order_and_do_not_overlap() -> None:
    dates = make_dates()
    partition = assign_partitions(dates, "2000-06-30", "2000-09-29", gap=GAP)

    last_train = dates[partition == "train"].max()
    first_validation = dates[partition == "validation"].min()
    last_validation = dates[partition == "validation"].max()
    first_test = dates[partition == "test"].min()

    assert last_train < first_validation
    assert last_validation < first_test


def test_gap_drops_exactly_the_last_21_rows_before_each_boundary() -> None:
    dates = make_dates()
    partition = assign_partitions(dates, "2000-06-30", "2000-09-29", gap=GAP)
    by_date = pd.Series(partition.values, index=dates)

    assert (partition == "gap").sum() == 2 * GAP
    assert (by_date[:"2000-06-30"].tail(GAP) == "gap").all()
    assert (by_date["2000-07-01":"2000-09-29"].tail(GAP) == "gap").all()


def test_no_training_target_window_reaches_validation() -> None:
    dates = make_dates()
    partition = assign_partitions(dates, "2000-06-30", "2000-09-29", gap=GAP)

    last_train_row = partition.index[partition == "train"].max()
    first_validation_row = partition.index[partition == "validation"].min()

    # The last training target covers rows last_train_row + 1 ... + GAP.
    assert last_train_row + GAP < first_validation_row


def test_boundaries_out_of_order_are_rejected() -> None:
    with pytest.raises(ValueError, match="earlier than"):
        assign_partitions(make_dates(), "2000-09-29", "2000-06-30", gap=GAP)


def test_threshold_uses_training_rows_only() -> None:
    frame = pd.DataFrame(
        {
            "partition": ["train"] * 6 + ["test"] * 3,
            "vol_fwd_21d": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 1.0, 2.0, 3.0],
        }
    )
    _, threshold = add_high_vol_label(frame, "vol_fwd_21d", quantile=0.5)

    changed_test = frame.copy()
    changed_test.loc[frame["partition"] == "test", "vol_fwd_21d"] = 999.0
    _, threshold_after_test_change = add_high_vol_label(
        changed_test, "vol_fwd_21d", quantile=0.5
    )

    assert threshold == pytest.approx(35.0)
    assert threshold_after_test_change == pytest.approx(threshold)


def test_fixture_dataset_declares_all_three_tasks() -> None:
    dataset = load_project_dataset(load_config("configs/treasury_fixture.toml"))
    observations = dataset.observations

    assert set(dataset.tasks) == {"regression", "classification", "unsupervised"}
    assert set(observations["partition"]) == {"train", "validation", "test"}
    assert set(observations["high_vol"]) <= {0, 1}
    assert dataset.tasks["classification"].target_column == "high_vol"