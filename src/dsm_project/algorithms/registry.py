"""Explicit registry for student-owned algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student.boosting import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from dsm_project.algorithms.student.dbscan import DBSCAN
from dsm_project.algorithms.student.forest import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.kmeans import KMeans
from dsm_project.algorithms.student.knn import (
    KNeighborsClassifier,
    KNeighborsRegressor,
)
from dsm_project.algorithms.student.linear import GradientDescentLinearRegression
from dsm_project.algorithms.student.logistic import GradientDescentLogisticRegression
from dsm_project.algorithms.student.neural_net import MLPClassifier, MLPRegressor
from dsm_project.algorithms.student.pca import PCA
from dsm_project.algorithms.student.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)

EstimatorFactory = Callable[..., Any]

# The transparent linear regressor is the completed exemplar. Students add
# reviewed implementations here; trusted-library references do not belong in
# this mapping.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "batch_linear_regression": BatchLinearRegressor,
    "student_linear_regression": GradientDescentLinearRegression,
    "student_logistic_regression": GradientDescentLogisticRegression,
    "student_knn_regressor": KNeighborsRegressor,
    "student_knn_classifier": KNeighborsClassifier,
    "student_tree_regressor": DecisionTreeRegressor,
    "student_tree_classifier": DecisionTreeClassifier,
    "student_forest_regressor": RandomForestRegressor,
    "student_forest_classifier": RandomForestClassifier,
    "student_boosting_regressor": GradientBoostingRegressor,
    "student_boosting_classifier": GradientBoostingClassifier,
    "student_neural_net_classifier": MLPClassifier,
    "student_neural_net_regressor": MLPRegressor,
    "student_pca": PCA,
    "student_kmeans": KMeans,
    "student_dbscan": DBSCAN,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations."""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered student estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Explicit constructor parameters for the selected estimator.

    Raises
    ------
    ValueError
        If ``name`` has not been registered as student-owned code.
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
