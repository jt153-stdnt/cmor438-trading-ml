"""Student principal component analysis by singular value decomposition."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, TransformerMixin

from dsm_project.algorithms.student.linear import _as_feature_matrix


class PCA(TransformerMixin, BaseEstimator):
    r"""Principal component analysis computed from the SVD of centered data.

    With training rows centered by their column means,
    :math:`X_c = X - \bar{x}`, the singular value decomposition
    :math:`X_c = U S V^\top` gives the principal directions as the rows of
    :math:`V^\top`. Component :math:`k` is the unit direction of largest
    remaining variance, orthogonal to the earlier ones, and its variance is

    .. math::

        \lambda_k = \frac{s_k^2}{n - 1} .

    A row's scores are its coordinates along the kept components,
    :math:`z = (x - \bar{x}) V_k`, and :math:`\hat{x} = \bar{x} + z V_k^\top`
    maps scores back to the original space.

    Parameters
    ----------
    n_components : int, float, or None, default=None
        Components to keep. An int keeps that many; a float in (0, 1) keeps
        the fewest components whose explained variance ratios sum to at least
        that share; ``None`` keeps ``min(n_samples, n_features)``.

    Attributes
    ----------
    components_ : ndarray of shape (n_components_, n_features)
        Unit-length principal directions, in order of explained variance.
        Each is signed so its largest-magnitude entry is positive.
    explained_variance_ : ndarray of shape (n_components_,)
        Variance of the data along each component.
    explained_variance_ratio_ : ndarray of shape (n_components_,)
        Share of the total variance explained by each component.
    singular_values_ : ndarray of shape (n_components_,)
        Singular values of the centered training data.
    mean_ : ndarray of shape (n_features,)
        Training column means used for centering.
    n_components_ : int
        Number of components kept.
    n_features_in_ : int
        Number of features seen during fitting.
    """

    def __init__(self, n_components: int | float | None = None) -> None:
        self.n_components = n_components

    def fit(self, features: ArrayLike, targets: object = None) -> Self:
        """Find the principal components of the training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs with at least two rows.
        targets : None
            Ignored; present for scikit-learn compatibility.

        Returns
        -------
        PCA
            The fitted transformer.

        Raises
        ------
        ValueError
            If ``n_components`` is invalid or the inputs are empty, have
            fewer than two rows, or are not finite.
        """

        array = _as_feature_matrix(features)
        sample_count, feature_count = array.shape
        if sample_count < 2:
            raise ValueError("PCA needs at least two observations")
        largest = min(sample_count, feature_count)

        self.mean_ = array.mean(axis=0)
        _, singular_values, directions = np.linalg.svd(
            array - self.mean_, full_matrices=False
        )
        # Make each direction's largest-magnitude loading positive.
        biggest = np.argmax(np.abs(directions), axis=1)
        signs = np.sign(directions[np.arange(directions.shape[0]), biggest])
        directions = directions * signs[:, None]

        variances = singular_values**2 / (sample_count - 1)
        total = variances.sum()
        ratios = variances / total if total > 0 else np.zeros_like(variances)
        keep = self._resolve_n_components(largest, ratios)

        self.components_ = directions[:keep]
        self.singular_values_ = singular_values[:keep]
        self.explained_variance_ = variances[:keep]
        self.explained_variance_ratio_ = ratios[:keep]
        self.n_components_ = keep
        self.n_features_in_ = feature_count
        return self

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Project rows onto the kept principal components.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples, n_components_)
            Principal component scores.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the inputs have the wrong shape or are not finite.
        """

        self._check_fitted()
        array = _with_columns(features, self.n_features_in_)
        return (array - self.mean_) @ self.components_.T

    def inverse_transform(self, scores: ArrayLike) -> NDArray[np.float64]:
        """Map component scores back to the original feature space.

        Parameters
        ----------
        scores : array-like of shape (n_samples, n_components_)
            Principal component scores.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Reconstructed rows; exact when every component was kept.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the scores have the wrong shape or are not finite.
        """

        self._check_fitted()
        array = _with_columns(scores, self.n_components_)
        return array @ self.components_ + self.mean_

    def _check_fitted(self) -> None:
        if not hasattr(self, "components_"):
            raise RuntimeError("fit must be called before transform")

    def _resolve_n_components(self, largest: int, ratios: NDArray[np.float64]) -> int:
        setting = self.n_components
        if setting is None:
            return largest
        if isinstance(setting, (int, np.integer)) and not isinstance(setting, bool):
            if not 1 <= setting <= largest:
                raise ValueError(
                    f"n_components must be between 1 and {largest} for this data"
                )
            return int(setting)
        if isinstance(setting, float) and 0.0 < setting < 1.0:
            cumulative = np.cumsum(ratios)
            return int(min(np.searchsorted(cumulative, setting) + 1, largest))
        raise ValueError(
            "n_components must be None, a positive int, or a float in (0, 1)"
        )


def _with_columns(values: ArrayLike, columns: int) -> NDArray[np.float64]:
    """Validate a finite 2-D array with the expected number of columns."""

    array = _as_feature_matrix(values)
    if array.shape[1] != columns:
        raise ValueError(f"expected {columns} features, got {array.shape[1]}")
    return array