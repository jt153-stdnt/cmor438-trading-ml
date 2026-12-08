"""Student multilayer perceptrons trained with backpropagation and Adam."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.linear import _as_feature_matrix
from dsm_project.algorithms.student.logistic import sigmoid

ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8
EPOCHS_WITHOUT_PROGRESS = 10


def _softmax(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Row-wise softmax, shifted by the row maximum for stability."""

    shifted = np.exp(scores - scores.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


class _MLPBase(BaseEstimator):
    """Shared network, backpropagation, and Adam training for both models."""

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (32,),
        learning_rate: float = 0.001,
        max_epochs: int = 200,
        batch_size: int = 64,
        alpha: float = 0.0001,
        tolerance: float = 1e-6,
        random_state: int | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.alpha = alpha
        self.tolerance = tolerance
        self.random_state = random_state

    def _output(self, scores: NDArray[np.float64]) -> NDArray[np.float64]:
        """Turn last-layer scores into predictions (identity by default)."""

        return scores

    def _data_loss(
        self, outputs: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> float:
        """Return the mean loss of the outputs against the targets."""

        raise NotImplementedError

    def _forward(
        self, inputs: NDArray[np.float64]
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
        """Return every layer's activations and the network output."""

        activations = [inputs]
        last = len(self.coefs_) - 1
        for layer, (weights, bias) in enumerate(
            zip(self.coefs_, self.intercepts_, strict=True)
        ):
            scores = activations[-1] @ weights + bias
            if layer < last:
                activations.append(np.maximum(scores, 0.0))
            else:
                return activations, self._output(scores)
        raise AssertionError("the network always has an output layer")

    def _loss_and_gradients(
        self, inputs: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> tuple[float, list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        """Return the penalized loss and its gradients by backpropagation."""

        count = inputs.shape[0]
        activations, outputs = self._forward(inputs)
        penalty = sum(float(np.sum(weights**2)) for weights in self.coefs_)
        loss = self._data_loss(outputs, targets) + 0.5 * self.alpha * penalty / count

        # For identity + squared error, sigmoid + log loss, and softmax +
        # cross-entropy alike, the gradient at the output scores is (y_hat - y)/n.
        delta = (outputs - targets) / count
        weight_gradients: list[NDArray[np.float64]] = [np.empty(0)] * len(self.coefs_)
        bias_gradients: list[NDArray[np.float64]] = [np.empty(0)] * len(self.coefs_)
        for layer in range(len(self.coefs_) - 1, -1, -1):
            weight_gradients[layer] = (
                activations[layer].T @ delta + self.alpha * self.coefs_[layer] / count
            )
            bias_gradients[layer] = delta.sum(axis=0)
            if layer > 0:
                delta = (delta @ self.coefs_[layer].T) * (activations[layer] > 0.0)
        return loss, weight_gradients, bias_gradients

    def _train(
        self, features: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> None:
        """Standardize inputs, initialize weights, and run mini-batch Adam."""

        self._validate_parameters()
        rng = np.random.default_rng(self.random_state)
        self.x_mean_ = features.mean(axis=0)
        scale = features.std(axis=0)
        self.x_scale_ = np.where(scale > 0.0, scale, 1.0)
        inputs = (features - self.x_mean_) / self.x_scale_

        sizes = [inputs.shape[1], *self.hidden_layer_sizes, targets.shape[1]]
        self.coefs_ = []
        self.intercepts_ = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True):
            bound = np.sqrt(6.0 / (fan_in + fan_out))  # Glorot uniform
            self.coefs_.append(rng.uniform(-bound, bound, size=(fan_in, fan_out)))
            self.intercepts_.append(rng.uniform(-bound, bound, size=fan_out))

        parameters = [*self.coefs_, *self.intercepts_]
        first_moment = [np.zeros_like(value) for value in parameters]
        second_moment = [np.zeros_like(value) for value in parameters]
        step = 0
        count = inputs.shape[0]
        batch = min(self.batch_size, count)
        losses: list[float] = []
        best_loss = np.inf
        stalled = 0
        for _ in range(self.max_epochs):
            order = rng.permutation(count)
            for start in range(0, count, batch):
                rows = order[start : start + batch]
                _, weight_grads, bias_grads = self._loss_and_gradients(
                    inputs[rows], targets[rows]
                )
                step += 1
                for index, gradient in enumerate([*weight_grads, *bias_grads]):
                    first_moment[index] = (
                        ADAM_BETA1 * first_moment[index] + (1 - ADAM_BETA1) * gradient
                    )
                    second_moment[index] = (
                        ADAM_BETA2 * second_moment[index]
                        + (1 - ADAM_BETA2) * gradient**2
                    )
                    corrected_first = first_moment[index] / (1 - ADAM_BETA1**step)
                    corrected_second = second_moment[index] / (1 - ADAM_BETA2**step)
                    parameters[index] -= (
                        self.learning_rate
                        * corrected_first
                        / (np.sqrt(corrected_second) + ADAM_EPSILON)
                    )

            epoch_loss, _, _ = self._loss_and_gradients(inputs, targets)
            losses.append(epoch_loss)
            if epoch_loss < best_loss - self.tolerance:
                best_loss = epoch_loss
                stalled = 0
            else:
                stalled += 1
                if stalled >= EPOCHS_WITHOUT_PROGRESS:
                    break

        self.loss_curve_ = np.asarray(losses)
        self.n_epochs_ = len(losses)
        self.n_features_in_ = features.shape[1]

    def _network_output(self, features: ArrayLike) -> NDArray[np.float64]:
        """Validate inputs and return the raw network output."""

        if not hasattr(self, "coefs_"):
            raise RuntimeError("fit must be called before predict")
        array = _as_feature_matrix(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} features, got {array.shape[1]}"
            )
        _, outputs = self._forward((array - self.x_mean_) / self.x_scale_)
        return outputs

    def _validate_parameters(self) -> None:
        sizes = self.hidden_layer_sizes
        if not isinstance(sizes, (tuple, list)) or not all(
            isinstance(size, (int, np.integer))
            and not isinstance(size, bool)
            and size > 0
            for size in sizes
        ):
            raise ValueError("hidden_layer_sizes must be a tuple of positive integers")
        if not _is_positive_number(self.learning_rate):
            raise ValueError("learning_rate must be positive and finite")
        if not _is_positive_integer(self.max_epochs):
            raise ValueError("max_epochs must be a positive integer")
        if not _is_positive_integer(self.batch_size):
            raise ValueError("batch_size must be a positive integer")
        if not _is_positive_number(self.alpha) and self.alpha != 0:
            raise ValueError("alpha must be nonnegative and finite")
        if not _is_positive_number(self.tolerance) and self.tolerance != 0:
            raise ValueError("tolerance must be nonnegative and finite")


def _is_positive_number(value: object) -> bool:
    return (
        isinstance(value, (int, float, np.number))
        and not isinstance(value, bool)
        and bool(np.isfinite(value))
        and value > 0
    )


def _is_positive_integer(value: object) -> bool:
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and value > 0
    )


class MLPRegressor(RegressorMixin, _MLPBase):
    r"""Multilayer perceptron for regression, trained with backpropagation.

    Inputs are standardized, then passed through hidden layers

    .. math::

        h^{(\ell)} = \operatorname{ReLU}(h^{(\ell-1)} W^{(\ell)} + b^{(\ell)}),
        \qquad \operatorname{ReLU}(z) = \max(z, 0),

    and a linear output layer. Targets are standardized internally, and the
    network minimizes

    .. math::

        \frac{1}{2n} \sum_i (\hat{y}_i - y_i)^2
        + \frac{\alpha}{2n} \sum_\ell \lVert W^{(\ell)} \rVert^2

    with mini-batch Adam. Gradients come from backpropagation (the chain rule
    applied layer by layer from the output back to the input).

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(32,)
        Units in each hidden layer; ``()`` gives plain linear regression.
    learning_rate : float, default=0.001
        Adam step size.
    max_epochs : int, default=200
        Maximum passes through the training data.
    batch_size : int, default=64
        Rows per gradient step (capped at the number of rows).
    alpha : float, default=0.0001
        L2 penalty on the weights.
    tolerance : float, default=1e-6
        Training stops after 10 epochs that each fail to lower the best loss
        by more than this amount.
    random_state : int or None, default=None
        Seed for the initial weights and the mini-batch order.

    Attributes
    ----------
    coefs_, intercepts_ : list of ndarray
        Weight matrix and bias vector of each layer.
    loss_curve_ : ndarray of shape (n_epochs_,)
        Training loss (standardized units) after each epoch.
    n_epochs_ : int
        Epochs actually run.
    x_mean_, x_scale_ : ndarray of shape (n_features,)
        Training means and standard deviations used to standardize inputs.
    y_mean_, y_scale_ : float
        Training target mean and standard deviation.
    n_features_in_ : int
        Number of features seen during fitting.
    """

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Train the network on training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        targets : array-like of shape (n_samples,)
            Finite training responses.

        Returns
        -------
        MLPRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs are empty, misaligned,
            or not finite.
        """

        array = _as_feature_matrix(features)
        target_array = np.asarray(targets, dtype=float)
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(target_array).all():
            raise ValueError("targets must be finite")
        self.y_mean_ = float(target_array.mean())
        scale = float(target_array.std())
        self.y_scale_ = scale if scale > 0.0 else 1.0
        standardized = (target_array - self.y_mean_) / self.y_scale_
        self._train(array, standardized[:, None])
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict responses in the original target units.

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
        """

        outputs = self._network_output(features)
        return outputs[:, 0] * self.y_scale_ + self.y_mean_

    def _data_loss(
        self, outputs: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> float:
        return float(0.5 * np.mean(np.sum((outputs - targets) ** 2, axis=1)))


class MLPClassifier(ClassifierMixin, _MLPBase):
    r"""Multilayer perceptron for classification, trained with backpropagation.

    The hidden layers match :class:`MLPRegressor`. With two classes the output
    is one unit with a sigmoid, :math:`p = \sigma(z)`; with more classes it is
    a softmax, :math:`p_c = e^{z_c} / \sum_k e^{z_k}`. The network minimizes
    the cross-entropy

    .. math::

        -\frac{1}{n} \sum_i \sum_c y_{ic} \log p_{ic}
        + \frac{\alpha}{2n} \sum_\ell \lVert W^{(\ell)} \rVert^2 .

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(32,)
        Units in each hidden layer; ``()`` gives logistic regression.
    learning_rate : float, default=0.001
        Adam step size.
    max_epochs : int, default=200
        Maximum passes through the training data.
    batch_size : int, default=64
        Rows per gradient step (capped at the number of rows).
    alpha : float, default=0.0001
        L2 penalty on the weights.
    tolerance : float, default=1e-6
        Training stops after 10 epochs that each fail to lower the best loss
        by more than this amount.
    random_state : int or None, default=None
        Seed for the initial weights and the mini-batch order.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
    coefs_, intercepts_ : list of ndarray
        Weight matrix and bias vector of each layer.
    loss_curve_ : ndarray of shape (n_epochs_,)
        Training cross-entropy after each epoch.
    n_epochs_ : int
        Epochs actually run.
    x_mean_, x_scale_ : ndarray of shape (n_features,)
        Training means and standard deviations used to standardize inputs.
    n_features_in_ : int
        Number of features seen during fitting.
    """

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        """Train the network on training labels.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        labels : array-like of shape (n_samples,)
            Training labels with at least two distinct values.

        Returns
        -------
        MLPClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid, there is only one class, or the inputs
            are empty, misaligned, or not finite.
        """

        array = _as_feature_matrix(features)
        label_array = np.asarray(labels)
        if label_array.shape != (array.shape[0],):
            raise ValueError("labels must contain one value per observation")
        self.classes_, codes = np.unique(label_array, return_inverse=True)
        if self.classes_.size < 2:
            raise ValueError("labels must contain at least two classes")
        if self.classes_.size == 2:
            targets = codes[:, None].astype(float)
        else:
            targets = np.eye(self.classes_.size)[codes]
        self._train(array, targets)
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Probabilities in the order of ``classes_``; rows sum to 1.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        """

        outputs = self._network_output(features)
        if self.classes_.size == 2:
            return np.column_stack([1.0 - outputs[:, 0], outputs[:, 0]])
        return outputs

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the most probable class.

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

    def _output(self, scores: NDArray[np.float64]) -> NDArray[np.float64]:
        if scores.shape[1] == 1:
            return sigmoid(scores)
        return _softmax(scores)

    def _data_loss(
        self, outputs: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> float:
        clipped = np.clip(outputs, 1e-12, 1.0 - 1e-12)
        if outputs.shape[1] == 1:
            terms = targets * np.log(clipped) + (1.0 - targets) * np.log1p(-clipped)
            return float(-np.mean(terms))
        return float(-np.mean(np.sum(targets * np.log(clipped), axis=1)))