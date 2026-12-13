"""Student k-means clustering with k-means++ seeding and Lloyd iterations."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin

from dsm_project.algorithms.student.linear import _as_feature_matrix


def _squared_distances(
    points: NDArray[np.float64], centers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the squared Euclidean distance from every point to every center."""

    return ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)


class KMeans(ClusterMixin, BaseEstimator):
    r"""k-means clustering: split rows into k groups around k centers.

    k-means minimizes the inertia, the total squared distance from each row
    to the center of its cluster,

    .. math::

        J = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2 .

    Lloyd's algorithm alternates two steps that each can only lower
    :math:`J`: assign every row to its nearest center, then move every center
    to the mean of its rows. It stops when the centers barely move. Starting
    centers come from k-means++: the first is a random row, and each next one
    is a row drawn with probability proportional to its squared distance to
    the nearest center chosen so far. Because the result depends on the
    start, the whole procedure runs ``n_init`` times and keeps the lowest
    inertia.

    Features are used as given; standardize them first when their units
    differ.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters k.
    n_init : int, default=10
        Number of k-means++ starts; the run with the lowest inertia is kept.
    max_iter : int, default=300
        Maximum Lloyd iterations per start.
    tolerance : float, default=1e-4
        Stop when the total squared movement of the centers is at most
        ``tolerance`` times the mean feature variance.
    random_state : int or None, default=None
        Seed for the k-means++ draws.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Final centers (the mean of each cluster's rows).
    labels_ : ndarray of shape (n_samples,)
        Cluster index of each training row.
    inertia_ : float
        Total squared distance from training rows to their centers.
    n_iter_ : int
        Lloyd iterations used by the kept start.
    n_features_in_ : int
        Number of features seen during fitting.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        *,
        n_init: int = 10,
        max_iter: int = 300,
        tolerance: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: object = None) -> Self:
        """Find the clusters of the training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs with at least ``n_clusters`` rows.
        targets : None
            Ignored; present for scikit-learn compatibility.

        Returns
        -------
        KMeans
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid, there are fewer rows than clusters,
            or the inputs are empty or not finite.
        """

        self._validate_parameters()
        array = _as_feature_matrix(features)
        if array.shape[0] < self.n_clusters:
            raise ValueError(
                f"need at least n_clusters={self.n_clusters} observations, "
                f"got {array.shape[0]}"
            )
        rng = np.random.default_rng(self.random_state)
        threshold = self.tolerance * float(array.var(axis=0).mean())

        best = None
        for _ in range(self.n_init):
            centers = self._plus_plus_centers(array, rng)
            result = self._lloyd(array, centers, threshold)
            if best is None or result[2] < best[2]:
                best = result

        centers, labels, inertia, iterations = best
        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = inertia
        self.n_iter_ = iterations
        self.n_features_in_ = array.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.intp]:
        """Assign each row to its nearest center.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples,)
            Index of the nearest center for each row.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the inputs have the wrong shape or are not finite.
        """

        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("fit must be called before predict")
        array = _as_feature_matrix(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} features, got {array.shape[1]}"
            )
        return np.argmin(_squared_distances(array, self.cluster_centers_), axis=1)

    def _plus_plus_centers(
        self, points: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        """Choose starting centers with k-means++ seeding."""

        chosen = [int(rng.integers(points.shape[0]))]
        nearest = _squared_distances(points, points[chosen])[:, 0]
        for _ in range(1, self.n_clusters):
            total = nearest.sum()
            if total > 0:
                pick = int(rng.choice(points.shape[0], p=nearest / total))
            else:  # every row sits on a chosen center already
                pick = int(rng.integers(points.shape[0]))
            chosen.append(pick)
            nearest = np.minimum(
                nearest, _squared_distances(points, points[[pick]])[:, 0]
            )
        return points[chosen].copy()

    def _lloyd(
        self,
        points: NDArray[np.float64],
        centers: NDArray[np.float64],
        threshold: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.intp], float, int]:
        """Run Lloyd iterations from the given centers."""

        iterations = 0
        while iterations < self.max_iter:
            iterations += 1
            distances = _squared_distances(points, centers)
            labels = np.argmin(distances, axis=1)
            new_centers = centers.copy()
            for cluster in range(self.n_clusters):
                members = labels == cluster
                if members.any():
                    new_centers[cluster] = points[members].mean(axis=0)
                else:
                    # Restart an empty cluster at the row farthest from its center.
                    farthest = int(np.argmax(distances[np.arange(len(points)), labels]))
                    new_centers[cluster] = points[farthest]
            shift = float(((new_centers - centers) ** 2).sum())
            centers = new_centers
            if shift <= threshold:
                break

        distances = _squared_distances(points, centers)
        labels = np.argmin(distances, axis=1)
        inertia = float(distances[np.arange(len(points)), labels].sum())
        return centers, labels, inertia, iterations

    def _validate_parameters(self) -> None:
        for name in ("n_clusters", "n_init", "max_iter"):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, np.integer))
                or isinstance(value, bool)
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        tolerance = self.tolerance
        if (
            not isinstance(tolerance, (int, float, np.number))
            or isinstance(tolerance, bool)
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("tolerance must be nonnegative and finite")