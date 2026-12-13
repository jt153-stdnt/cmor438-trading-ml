"""Evaluation helpers that preserve task-specific meaning."""

from dsm_project.evaluation.comparison import comparison_table
from dsm_project.evaluation.temporal import (
    TemporalResult,
    block_bootstrap_interval,
    choose_threshold,
    evaluate_temporal,
    paired_block_bootstrap_difference,
    partition_rows,
)

__all__ = [
    "TemporalResult",
    "block_bootstrap_interval",
    "choose_threshold",
    "comparison_table",
    "evaluate_temporal",
    "paired_block_bootstrap_difference",
    "partition_rows",
]
