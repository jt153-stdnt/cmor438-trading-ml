"""Student binary logistic regression fit by batch gradient descent."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student.linear import _as_feature_matrix


def sigmoid(scores: ArrayLike) -> NDArray[np.float64]:
    r"""Numerically stable logistic function :math:`1 / (1 + e^{-t})`.

    Parameters
    ----------
    scores : array-like
        Real-valued scores :math:`t`.

    Returns
    -------
    ndarray
        Probabilities in :math:`[0, 1]`, with the same shape as ``scores``.

    Notes
    -----
    For negative scores the equivalent form :math:`e^{t} / (1 + e^{t})` is
    used, so ``exp`` is only ever applied to non-positive numbers and cannot
    overflow.
    """

    values = np.asarray(scores, dtype=float)
    exp_neg_abs = np.exp(-np.abs(values))
    return np.where(
        values >= 0, 1.0 / (1.0 + exp_neg_abs), exp_neg_abs / (1.0 + exp_neg_abs)
    )


def log_loss_terms(
    labels: NDArray[np.float64], scores: NDArray[np.float64]
) -> NDArray[np.float64]:
    r"""Per-observation log loss computed from scores, not probabilities.

    Uses :math:`-y \log \sigma(t) - (1-y) \log(1-\sigma(t))
    = y \log(1+e^{-t}) + (1-y) \log(1+e^{t})`, evaluated with
    ``numpy.logaddexp`` so extreme scores never produce ``log(0)``.

    Parameters
    ----------
    labels : ndarray of shape (n_samples,)
        Binary labels coded as 0.0 and 1.0.
    scores : ndarray of shape (n_samples,)
        Real-valued scores :math:`t`.

    Returns
    -------
    ndarray of shape (n_samples,)
        Nonnegative loss for each observation.
    """

    return labels * np.logaddexp(0.0, -scores) + (1.0 - labels) * np.logaddexp(
        0.0, scores
    )


class GradientDescentLogisticRegression(ClassifierMixin, BaseEstimator):
    r"""Binary logistic regression with optional L2 penalty and class weights.

    The model estimates :math:`P(y = 1 \mid x) = \sigma(z^\top w + b)` where
    :math:`\sigma(t) = 1 / (1 + e^{-t})` and :math:`z_j = (x_j - \mu_j) / s_j`
    are internally standardized features. It minimizes the weighted mean
    log loss

    .. math::

        L(w, b) = \frac{1}{n} \sum_{i=1}^{n} c_i \left[
            -y_i \log p_i - (1 - y_i) \log(1 - p_i) \right]
            + \frac{\lambda}{2} \lVert w \rVert^2 ,

    with :math:`p_i = \sigma(z_i^\top w + b)` and class weights :math:`c_i`.
    Each iteration steps against the gradient

    .. math::

        \nabla_w L = \frac{1}{n} Z^\top \big(c \odot (p - y)\big) + \lambda w,
        \qquad
        \nabla_b L = \frac{1}{n} \sum_i c_i (p_i - y_i) .

    After fitting, the weights are converted back to the original feature
    units, so ``coef_`` and ``intercept_`` apply to unscaled inputs.

    Parameters
    ----------
    learning_rate : float, default=0.5
        Positive step size for each gradient update.
    max_iterations : int, default=20_000
        Positive maximum number of gradient updates.
    tolerance : float, default=1e-7
        Nonnegative threshold on the gradient norm that stops fitting early.
    l2_penalty : float, default=0.0
        Nonnegative ridge strength :math:`\lambda` on standardized weights.
    class_weight : {None, "balanced"}, default=None
        ``None`` weights every observation equally. ``"balanced"`` sets
        :math:`c_i = n / (2 n_{y_i})`, so each class contributes equally to the
        loss; useful when one class is rare.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Sorted class labels; ``classes_[1]`` is the positive class.
    coef_ : ndarray of shape (n_features,)
        Weights in the original feature units (log-odds per unit).
    intercept_ : float
        Intercept in log-odds.
    feature_mean_ : ndarray of shape (n_features,)
        Training mean of each feature.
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
    Fitting is deterministic. On perfectly separable data the unpenalized
    weights grow without bound; use ``l2_penalty > 0`` in that case.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.5,
        max_iterations: int = 20_000,
        tolerance: float = 1e-7,
        l2_penalty: float = 0.0,
        class_weight: str | None = None,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.l2_penalty = l2_penalty
        self.class_weight = class_weight

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        """Fit the model to training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        labels : array-like of shape (n_samples,)
            Training labels with exactly two distinct values.

        Returns
        -------
        GradientDescentLogisticRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is out of range, the labels do not have exactly
            two classes, or the inputs are empty, misaligned, or not finite.
        """

        self._validate_parameters()
        array = _as_feature_matrix(features)
        label_array = np.asarray(labels)
        if label_array.shape != (array.shape[0],):
            raise ValueError("labels must contain one value per observation")
        classes = np.unique(label_array)
        if classes.size != 2:
            raise ValueError("labels must contain exactly two classes")
        binary = (label_array == classes[1]).astype(float)

        sample_weight = np.ones_like(binary)
        if self.class_weight == "balanced":
            positive_count = binary.sum()
            negative_count = binary.size - positive_count
            sample_weight = np.where(
                binary == 1.0,
                binary.size / (2.0 * positive_count),
                binary.size / (2.0 * negative_count),
            )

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
            scores = standardized @ weights + bias
            data_loss = float(np.mean(sample_weight * log_loss_terms(binary, scores)))
            penalty = 0.5 * self.l2_penalty * float(weights @ weights)
            losses.append(data_loss + penalty)

            weighted_error = sample_weight * (sigmoid(scores) - binary)
            weight_gradient = standardized.T @ weighted_error / sample_count
            weight_gradient += self.l2_penalty * weights
            bias_gradient = float(weighted_error.mean())
            squared_norm = weight_gradient @ weight_gradient + bias_gradient**2
            if np.sqrt(squared_norm) <= self.tolerance:
                converged = True
                break
            weights -= self.learning_rate * weight_gradient
            bias -= self.learning_rate * bias_gradient

        self.classes_ = classes
        self.coef_ = weights / scale
        self.intercept_ = float(bias - self.coef_ @ mean)
        self.feature_mean_ = mean
        self.feature_scale_ = scale
        self.loss_history_ = np.asarray(losses)
        self.n_iter_ = len(losses)
        self.converged_ = converged
        self.n_features_in_ = feature_count
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the log-odds of the positive class for each row.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples,)
            Scores :math:`x^\\top \\beta + b`.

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

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities for each row.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Column 0 is :math:`P(y = \\text{classes\\_}[0])`, column 1 is
            :math:`P(y = \\text{classes\\_}[1])`; each row sums to 1.
        """

        positive = sigmoid(self.decision_function(features))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the class whose probability is at least 0.5.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted labels drawn from ``classes_``.
        """

        positive = self.decision_function(features) >= 0.0
        return self.classes_[positive.astype(int)]

    def _validate_parameters(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if self.tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        if self.l2_penalty < 0:
            raise ValueError("l2_penalty must be nonnegative")
        if self.class_weight not in (None, "balanced"):
            raise ValueError('class_weight must be None or "balanced"')