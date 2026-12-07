"""Student k-nearest-neighbor regression and classification."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.linear import _as_feature_matrix

_CHUNK_ROWS = 512


class _NeighborsBase(BaseEstimator):
    """Shared fitting, validation, and neighbor search for both estimators."""

    def __init__(self, *, n_neighbors: int = 5, weights: str = "uniform") -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights

    def _fit_features(self, features: ArrayLike, targets: ArrayLike) -> NDArray:
        if not isinstance(self.n_neighbors, (int, np.integer)) or self.n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer")
        if self.weights not in ("uniform", "distance"):
            raise ValueError('weights must be "uniform" or "distance"')
        array = _as_feature_matrix(features)
        target_array = np.asarray(targets)
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if self.n_neighbors > array.shape[0]:
            raise ValueError("n_neighbors cannot exceed the number of training rows")

        mean = array.mean(axis=0)
        scale = array.std(axis=0)
        scale[scale == 0.0] = 1.0
        self.feature_mean_ = mean
        self.feature_scale_ = scale
        self.training_features_ = (array - mean) / scale
        self.n_features_in_ = array.shape[1]
        return target_array

    def kneighbors(
        self, features: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        """Find the ``n_neighbors`` nearest training rows for each query row.

        Parameters
        ----------
        features : array-like of shape (n_queries, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        distances : ndarray of shape (n_queries, n_neighbors)
            Euclidean distances in standardized units, nearest first.
        indices : ndarray of shape (n_queries, n_neighbors)
            Row positions of the neighbors in the training data. Equal
            distances are broken by the lower training row position.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the inputs have the wrong shape or are not finite.
        """

        if not hasattr(self, "training_features_"):
            raise RuntimeError("fit must be called before predict")
        array = _as_feature_matrix(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} features, got {array.shape[1]}"
            )
        queries = (array - self.feature_mean_) / self.feature_scale_
        train = self.training_features_
        train_norms = np.einsum("ij,ij->i", train, train)

        all_distances = []
        all_indices = []
        for start in range(0, queries.shape[0], _CHUNK_ROWS):
            chunk = queries[start : start + _CHUNK_ROWS]
            chunk_norms = np.einsum("ij,ij->i", chunk, chunk)
            squared = chunk_norms[:, None] + train_norms[None, :] - 2 * chunk @ train.T
            np.maximum(squared, 0.0, out=squared)
            order = np.argsort(squared, axis=1, kind="stable")[:, : self.n_neighbors]
            all_indices.append(order)
            all_distances.append(np.sqrt(np.take_along_axis(squared, order, axis=1)))
        return np.vstack(all_distances), np.vstack(all_indices)

    def _neighbor_weights(self, distances: NDArray[np.float64]) -> NDArray:
        """Return one weight per neighbor; exact matches take all the weight."""

        if self.weights == "uniform":
            return np.ones_like(distances)
        exact = distances == 0.0
        with np.errstate(divide="ignore"):
            inverse = 1.0 / distances
        return np.where(exact.any(axis=1, keepdims=True), exact.astype(float), inverse)


class KNeighborsRegressor(RegressorMixin, _NeighborsBase):
    r"""Predict the (weighted) average target of the k nearest training rows.

    Features are standardized with training means and standard deviations,
    then distance is Euclidean: :math:`d(x, x') = \lVert z - z' \rVert_2`.
    For a query with neighbor set :math:`N_k` and weights :math:`v_j`,

    .. math::

        \hat{y} = \frac{\sum_{j \in N_k} v_j \, y_j}{\sum_{j \in N_k} v_j},

    where :math:`v_j = 1` (``weights="uniform"``) or :math:`v_j = 1 / d_j`
    (``weights="distance"``; an exact match :math:`d_j = 0` gets all weight).

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors :math:`k`; at least 1 and at most the number of
        training rows.
    weights : {"uniform", "distance"}, default="uniform"
        How neighbors are weighted in the average.

    Attributes
    ----------
    training_features_ : ndarray of shape (n_samples, n_features)
        Standardized training inputs (kNN stores the data itself).
    training_targets_ : ndarray of shape (n_samples,)
        Training responses.
    feature_mean_ : ndarray of shape (n_features,)
        Training mean of each feature.
    feature_scale_ : ndarray of shape (n_features,)
        Training standard deviation of each feature (1.0 for constant ones).
    n_features_in_ : int
        Number of features seen during fitting.

    Notes
    -----
    Deterministic: equal distances are broken by training row order.
    Prediction costs :math:`O(n_{\text{train}} \, p)` per query.
    """

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store the standardized training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        targets : array-like of shape (n_samples,)
            Finite training responses.

        Returns
        -------
        KNeighborsRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs are empty, misaligned,
            or not finite.
        """

        target_array = self._fit_features(features, targets).astype(float)
        if not np.isfinite(target_array).all():
            raise ValueError("targets must be finite")
        self.training_targets_ = target_array
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict the response for each row.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples,)
            Weighted average of the neighbors' targets.
        """

        distances, indices = self.kneighbors(features)
        weights = self._neighbor_weights(distances)
        neighbor_targets = self.training_targets_[indices]
        return (weights * neighbor_targets).sum(axis=1) / weights.sum(axis=1)


class KNeighborsClassifier(ClassifierMixin, _NeighborsBase):
    r"""Predict the (weighted) majority class among the k nearest training rows.

    Distances are computed as in :class:`KNeighborsRegressor`. The
    probability of class :math:`c` is the weighted share of neighbors in
    that class,

    .. math::

        P(y = c \mid x) = \frac{\sum_{j \in N_k} v_j \,
            \mathbb{1}[y_j = c]}{\sum_{j \in N_k} v_j},

    and the predicted class is the one with the largest probability (ties go
    to the class that sorts first).

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors :math:`k`; at least 1 and at most the number of
        training rows.
    weights : {"uniform", "distance"}, default="uniform"
        How neighbors are weighted in the vote.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
    training_features_ : ndarray of shape (n_samples, n_features)
        Standardized training inputs.
    training_codes_ : ndarray of shape (n_samples,)
        Training labels as positions in ``classes_``.
    feature_mean_ : ndarray of shape (n_features,)
        Training mean of each feature.
    feature_scale_ : ndarray of shape (n_features,)
        Training standard deviation of each feature (1.0 for constant ones).
    n_features_in_ : int
        Number of features seen during fitting.

    Notes
    -----
    Deterministic: equal distances are broken by training row order and
    equal votes by class order.
    """

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        """Store the standardized training data and class labels.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        labels : array-like of shape (n_samples,)
            Training labels (any hashable values).

        Returns
        -------
        KNeighborsClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs are empty, misaligned,
            or not finite.
        """

        label_array = self._fit_features(features, labels)
        self.classes_, self.training_codes_ = np.unique(
            label_array, return_inverse=True
        )
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the weighted share of neighbors in each class.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Class probabilities in the order of ``classes_``; rows sum to 1.
        """

        distances, indices = self.kneighbors(features)
        weights = self._neighbor_weights(distances)
        codes = self.training_codes_[indices]
        votes = np.zeros((codes.shape[0], self.classes_.size))
        for position in range(self.classes_.size):
            votes[:, position] = (weights * (codes == position)).sum(axis=1)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the class with the largest weighted vote.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted labels drawn from ``classes_``.
        """

        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]