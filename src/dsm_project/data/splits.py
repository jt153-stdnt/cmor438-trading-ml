"""Time-ordered partitions with leakage gaps, and the training-only label."""

from __future__ import annotations

import pandas as pd

PARTITIONS = ("train", "validation", "test")


def assign_partitions(
    dates: pd.Series, train_end: str, validation_end: str, gap: int
) -> pd.Series:
    """Label each row train, validation, test, or gap by its date.

    The last ``gap`` rows of train and of validation are labeled "gap",
    because their forward targets reach into the next partition.
    """

    train_cutoff = pd.Timestamp(train_end)
    validation_cutoff = pd.Timestamp(validation_end)
    if not train_cutoff < validation_cutoff:
        raise ValueError("train_end must be earlier than validation_end")
    if not dates.is_monotonic_increasing:
        raise ValueError("Dates must be sorted ascending before splitting")

    partition = pd.Series("test", index=dates.index)
    partition[dates <= validation_cutoff] = "validation"
    partition[dates <= train_cutoff] = "train"

    for name in ("train", "validation"):
        rows = partition.index[partition == name]
        if len(rows) <= gap:
            raise ValueError(f"The {name} partition is too short for a {gap}-row gap")
        partition[rows[-gap:]] = "gap"

    if not (partition == "test").any():
        raise ValueError("The test partition is empty")
    return partition


def add_high_vol_label(
    frame: pd.DataFrame, target: str, quantile: float
) -> tuple[pd.DataFrame, float]:
    """Add ``high_vol`` using a threshold fit on training rows only.

    Returns the labeled frame and the threshold, so the cutoff can be
    reported and reused at prediction time.
    """

    training_targets = frame.loc[frame["partition"] == "train", target]
    threshold = float(training_targets.quantile(quantile))
    labeled = frame.copy()
    labeled["high_vol"] = (labeled[target] > threshold).astype(int)
    return labeled, threshold