"""Student DBSCAN density-based clustering."""

from __future__ import annotations

from collections import deque
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin

from dsm_project.algorithms.student.linear import _as_feature_matrix

NOISE = -1
ROWS_PER_BLOCK = 256


class DBSCAN(ClusterMixin, BaseEstimator):
    r"""DBSCAN: clusters are dense regions, and isolated rows are noise.

    The :math:`\varepsilon`-neighborhood of row :math:`x_i` is every row
    within Euclidean distance ``eps`` of it, the row itself included. A
    **core** row has at least ``min_samples`` rows in its neighborhood. Two
    core rows belong to the same cluster when a chain of core rows, each in
    the next one's neighborhood, connects them. A non-core row in some core
    row's neighborhood is a **border** row and joins that core row's cluster;
    every other row is **noise** and gets label -1.

    Clusters are discovered in order of their first core row, and a border
    row near two clusters joins the one discovered first, which matches
    scikit-learn. There is no randomness. Unlike k-means, the number of
    clusters is not chosen in advance, clusters can have any shape, and
    outliers are not forced into a cluster.

    Features are used as given; standardize them first when their units
    differ.

    Parameters
    ----------
    eps : float, default=0.5
        Neighborhood radius.
    min_samples : int, default=5
        Rows (including itself) a row's neighborhood needs to be core.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster index of each training row, or -1 for noise.
    core_sample_indices_ : ndarray of shape (n_core,)
        Indices of the core rows.
    components_ : ndarray of shape (n_core, n_features)
        The core rows themselves.
    n_clusters_ : int
        Number of clusters found (noise excluded).
    n_features_in_ : int
        Number of features seen during fitting.

    Notes
    -----
    DBSCAN describes the rows it was fit on and has no ``predict`` for new
    rows; use ``fit_predict`` or ``labels_``.
    """

    def __init__(self, eps: float = 0.5, *, min_samples: int = 5) -> None:
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, features: ArrayLike, targets: object = None) -> Self:
        """Find the dense clusters and noise rows of the data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs.
        targets : None
            Ignored; present for scikit-learn compatibility.

        Returns
        -------
        DBSCAN
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs are empty or not finite.
        """

        self._validate_parameters()
        array = _as_feature_matrix(features)
        neighborhoods = self._neighborhoods(array)
        is_core = np.array([len(found) >= self.min_samples for found in neighborhoods])

        labels = np.full(array.shape[0], NOISE, dtype=np.intp)
        cluster = 0
        for start in np.flatnonzero(is_core):
            if labels[start] != NOISE:
                continue
            # Grow a new cluster outward from this unclaimed core row.
            labels[start] = cluster
            queue = deque([start])
            while queue:
                row = queue.popleft()
                for neighbor in neighborhoods[row]:
                    if labels[neighbor] == NOISE:
                        labels[neighbor] = cluster
                        if is_core[neighbor]:
                            queue.append(neighbor)
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.components_ = array[is_core].copy()
        self.n_clusters_ = cluster
        self.n_features_in_ = array.shape[1]
        return self

    def _neighborhoods(self, points: NDArray[np.float64]) -> list[NDArray[np.intp]]:
        """Return, for each row, the indices of rows within ``eps``.

        Distances are computed a block of rows at a time so memory stays
        small even for thousands of rows.
        """

        found: list[NDArray[np.intp]] = []
        for start in range(0, points.shape[0], ROWS_PER_BLOCK):
            block = points[start : start + ROWS_PER_BLOCK]
            distances = np.sqrt(
                ((block[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)
            )
            for row in distances:
                found.append(np.flatnonzero(row <= self.eps))
        return found

    def _validate_parameters(self) -> None:
        eps = self.eps
        if (
            not isinstance(eps, (int, float, np.number))
            or isinstance(eps, bool)
            or not np.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError("eps must be positive and finite")
        min_samples = self.min_samples
        if (
            not isinstance(min_samples, (int, np.integer))
            or isinstance(min_samples, bool)
            or min_samples < 1
        ):
            raise ValueError("min_samples must be a positive integer")