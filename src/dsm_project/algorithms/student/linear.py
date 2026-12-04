from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin


class GradientDescentLinearRegression(RegressorMixin, BaseEstimator):
    r"""Linear regression with optional L2 penalty, fit by gradient descent.

    The model predicts :math:`\hat{y} = X\beta + b`. Features are
    standardized internally to :math:`z_j = (x_j - \mu_j) / s_j`, and the
    weights :math:`w` on the standardized features minimize

    .. math::

        L(w, b) = \frac{1}{2n} \sum_{i=1}^{n} (z_i^\top w + b - y_i)^2
                  + \frac{\lambda}{2} \lVert w \rVert^2 .

    Each iteration takes one step against the gradient

    .. math::

        \nabla_w L = \frac{1}{n} Z^\top r + \lambda w, \qquad
        \nabla_b L = \frac{1}{n} \sum_i r_i, \qquad r = Zw + b - y .

    After fitting, the weights are converted back to the original feature
    units, so ``coef_`` and ``intercept_`` apply to unscaled inputs.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Positive step size for each gradient update.
    max_iterations : int, default=10_000
        Positive maximum number of gradient updates.
    tolerance : float, default=1e-8
        Nonnegative threshold on the gradient norm that stops fitting early.
    l2_penalty : float, default=0.0
        Nonnegative ridge strength :math:`\lambda` on standardized weights.
        Zero gives ordinary least squares.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Weights in the original feature units.
    intercept_ : float
        Intercept in the original target units.
    feature_mean_ : ndarray of shape (n_features,)
        Training mean of each feature, used for standardization.
    feature_scale_ : ndarray of shape (n_features,)
        Training standard deviation of each feature (1.0 for constant ones).
    loss_history_ : ndarray of shape (n_iter_,)
        Objective value before each update.
    n_iter_ : int
        Number of updates performed.
    converged_ : bool
        Whether the gradient norm fell below ``tolerance``.
    n_features_in_ : int
        Number of features seen during fitting.

    Notes
    -----
    Gradient descent has no randomness: the same data and parameters always
    give the same fit. Standardization makes one learning rate work for
    features on very different scales (for example yields in percent and
    volatility in basis points).
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        max_iterations: int = 10_000,
        tolerance: float = 1e-8,
        l2_penalty: float = 0.0,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.l2_penalty = l2_penalty

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the model to training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        targets : array-like of shape (n_samples,)
            Finite training responses.

        Returns
        -------
        GradientDescentLinearRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is out of range, or the inputs are empty,
            misaligned, the wrong shape, or not finite.
        """

        self._validate_parameters()
        array = _as_feature_matrix(features)
        target_array = np.asarray(targets, dtype=float)
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(target_array).all():
            raise ValueError("targets must be finite")

        mean = array.mean(axis=0)
        scale = array.std(axis=0)
        scale[scale == 0.0] = 1.0
        standardized = (array - mean) / scale

        sample_count, feature_count = standardized.shape
        weights = np.zeros(feature_count)
        bias = 0.0
        losses: list[float] = []
        converged = False
        for _ in range(self.max_iterations):
            residual = standardized @ weights + bias - target_array
            penalty = 0.5 * self.l2_penalty * float(weights @ weights)
            losses.append(0.5 * float(np.mean(residual**2)) + penalty)

            weight_gradient = standardized.T @ residual / sample_count
            weight_gradient += self.l2_penalty * weights
            bias_gradient = float(residual.mean())
            squared_norm = weight_gradient @ weight_gradient + bias_gradient**2
            gradient_norm = np.sqrt(squared_norm)
            if gradient_norm <= self.tolerance:
                converged = True
                break
            weights -= self.learning_rate * weight_gradient
            bias -= self.learning_rate * bias_gradient

        self.coef_ = weights / scale
        self.intercept_ = float(bias - self.coef_ @ mean)
        self.feature_mean_ = mean
        self.feature_scale_ = scale
        self.loss_history_ = np.asarray(losses)
        self.n_iter_ = len(losses)
        self.converged_ = converged
        self.n_features_in_ = feature_count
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
            Predicted responses.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the inputs have the wrong shape or are not finite.
        """

        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict")
        array = _as_feature_matrix(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} features, got {array.shape[1]}"
            )
        return array @ self.coef_ + self.intercept_

    def _validate_parameters(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if self.tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        if self.l2_penalty < 0:
            raise ValueError("l2_penalty must be nonnegative")


def _as_feature_matrix(features: ArrayLike) -> NDArray[np.float64]:
    """Return a finite, nonempty two-dimensional float array."""

    array = np.asarray(features, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("features must be a nonempty two-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError("features must be finite")
    return array