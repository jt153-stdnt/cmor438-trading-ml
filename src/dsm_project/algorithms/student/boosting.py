"""Student gradient boosting built from the student CART regression tree."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.linear import _as_feature_matrix
from dsm_project.algorithms.student.logistic import sigmoid
from dsm_project.algorithms.student.trees import DecisionTreeRegressor


class _BoostingBase(BaseEstimator):
    """Shared stage-wise fitting, validation, and scoring for both models."""

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int | None = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state

    def _initial_score(self, targets: NDArray[np.float64]) -> float:
        """Return the constant score that minimizes the loss."""

        raise NotImplementedError

    def _residuals(
        self, targets: NDArray[np.float64], scores: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the negative gradient of the loss at the current scores."""

        raise NotImplementedError

    def _loss(self, targets: NDArray[np.float64], scores: NDArray[np.float64]) -> float:
        """Return the mean training loss at the current scores."""

        raise NotImplementedError

    def _update_leaves(
        self,
        tree: DecisionTreeRegressor,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        scores: NDArray[np.float64],
    ) -> None:
        """Optionally replace leaf values with a better step (default: keep)."""

    def _boost(
        self, features: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> None:
        """Fit ``n_estimators`` trees, each to the current residuals."""

        self._validate_parameters()
        rng = np.random.default_rng(self.random_state)
        sample_count = features.shape[0]
        in_bag_count = max(1, int(round(self.subsample * sample_count)))

        self.init_ = self._initial_score(targets)
        scores = np.full(sample_count, self.init_)
        trees: list[DecisionTreeRegressor] = []
        losses: list[float] = []
        for _ in range(self.n_estimators):
            tree_seed = int(rng.integers(2**32))
            if in_bag_count < sample_count:
                rows = np.sort(rng.choice(sample_count, in_bag_count, replace=False))
            else:
                rows = np.arange(sample_count)

            residuals = self._residuals(targets, scores)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=tree_seed,
            )
            tree.fit(features[rows], residuals[rows])
            self._update_leaves(tree, features[rows], targets[rows], scores[rows])

            scores = scores + self.learning_rate * tree.predict(features)
            trees.append(tree)
            losses.append(self._loss(targets, scores))

        self.estimators_ = trees
        self.train_loss_ = np.asarray(losses)
        self.n_features_in_ = features.shape[1]
        if trees:
            importances = np.mean([tree.feature_importances_ for tree in trees], axis=0)
        else:
            importances = np.zeros(features.shape[1])
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances

    def _raw_scores(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return F(x) = init + learning_rate * sum of tree outputs."""

        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before predict")
        array = _as_feature_matrix(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} features, got {array.shape[1]}"
            )
        scores = np.full(array.shape[0], self.init_)
        for tree in self.estimators_:
            scores += self.learning_rate * tree.predict(array)
        return scores

    def _validate_parameters(self) -> None:
        if (
            not isinstance(self.n_estimators, (int, np.integer))
            or isinstance(self.n_estimators, bool)
            or self.n_estimators < 0
        ):
            raise ValueError("n_estimators must be a nonnegative integer")
        if (
            not isinstance(self.learning_rate, (int, float, np.number))
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be positive and finite")
        if (
            not isinstance(self.subsample, (int, float, np.number))
            or not 0.0 < self.subsample <= 1.0
        ):
            raise ValueError("subsample must be in (0, 1]")


class GradientBoostingRegressor(RegressorMixin, _BoostingBase):
    r"""Gradient boosting with shallow regression trees and squared loss.

    The model is a sum of trees built one after another,

    .. math::

        F_0(x) = \bar{y}, \qquad
        F_m(x) = F_{m-1}(x) + \nu \, h_m(x) ,

    where :math:`\nu` is ``learning_rate`` and tree :math:`h_m` is fit to the
    residuals :math:`r_i = y_i - F_{m-1}(x_i)`, the negative gradient of
    :math:`\tfrac12 (y - F)^2`. Each tree fixes part of what the previous
    trees still get wrong.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting rounds (trees).
    learning_rate : float, default=0.1
        Shrinkage :math:`\nu` applied to every tree; smaller values need more
        rounds but usually generalize better.
    max_depth : int or None, default=3
        Depth of each tree; shallow trees are typical for boosting.
    min_samples_leaf : int, default=1
        Minimum rows each child must keep.
    subsample : float, default=1.0
        Share of rows, drawn without replacement, that each tree sees.
        Values below 1 give stochastic gradient boosting.
    random_state : int or None, default=None
        Seed for row subsampling.

    Attributes
    ----------
    init_ : float
        Starting prediction :math:`F_0` (the mean training target).
    estimators_ : list of DecisionTreeRegressor
        Trees in the order they were fit.
    train_loss_ : ndarray of shape (n_estimators,)
        Training mean squared error after each round.
    feature_importances_ : ndarray of shape (n_features,)
        Tree importances averaged and normalized to sum to 1.
    n_features_in_ : int
        Number of features seen during fitting.
    """

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the boosted trees on training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        targets : array-like of shape (n_samples,)
            Finite training responses.

        Returns
        -------
        GradientBoostingRegressor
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
        self._boost(array, target_array)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict :math:`F(x)`, the starting value plus all scaled trees.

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

        return self._raw_scores(features)

    def _initial_score(self, targets: NDArray[np.float64]) -> float:
        return float(targets.mean())

    def _residuals(
        self, targets: NDArray[np.float64], scores: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return targets - scores

    def _loss(self, targets: NDArray[np.float64], scores: NDArray[np.float64]) -> float:
        return float(np.mean((targets - scores) ** 2))


class GradientBoostingClassifier(ClassifierMixin, _BoostingBase):
    r"""Binary gradient boosting with shallow trees and logistic loss.

    The model scores each row with log-odds :math:`F(x)` and predicts
    :math:`p(x) = \sigma(F(x))`. It starts from the training base rate,
    :math:`F_0 = \log\bigl(\bar{y} / (1 - \bar{y})\bigr)`, and each round fits
    a regression tree to the residuals :math:`y_i - p_i`, the negative
    gradient of the log loss. Each leaf :math:`R` then takes the Newton step

    .. math::

        \gamma_R = \frac{\sum_{i \in R} (y_i - p_i)}
                        {\sum_{i \in R} p_i (1 - p_i)} ,

    and :math:`F \leftarrow F + \nu \, \gamma_{R(x)}`.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting rounds (trees).
    learning_rate : float, default=0.1
        Shrinkage :math:`\nu` applied to every tree.
    max_depth : int or None, default=3
        Depth of each tree.
    min_samples_leaf : int, default=1
        Minimum rows each child must keep.
    subsample : float, default=1.0
        Share of rows, drawn without replacement, that each tree sees.
    random_state : int or None, default=None
        Seed for row subsampling.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Sorted class labels; the second is the positive class.
    init_ : float
        Starting log-odds :math:`F_0`.
    estimators_ : list of DecisionTreeRegressor
        Trees with Newton-step leaf values, in the order they were fit.
    train_loss_ : ndarray of shape (n_estimators,)
        Training mean log loss after each round.
    feature_importances_ : ndarray of shape (n_features,)
        Tree importances averaged and normalized to sum to 1.
    n_features_in_ : int
        Number of features seen during fitting.
    """

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        """Fit the boosted trees on binary training labels.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        labels : array-like of shape (n_samples,)
            Training labels with exactly two distinct values.

        Returns
        -------
        GradientBoostingClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid, the labels are not binary, or the
            inputs are empty, misaligned, or not finite.
        """

        array = _as_feature_matrix(features)
        label_array = np.asarray(labels)
        if label_array.shape != (array.shape[0],):
            raise ValueError("labels must contain one value per observation")
        self.classes_, codes = np.unique(label_array, return_inverse=True)
        if self.classes_.size != 2:
            raise ValueError("labels must contain exactly two classes (binary)")
        self._boost(array, codes.astype(float))
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the log-odds :math:`F(x)` of the positive class.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples,)
            Log-odds scores; positive means the second class is more likely.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        """

        return self._raw_scores(features)

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities :math:`[1 - p(x), p(x)]`.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Probabilities in the order of ``classes_``; rows sum to 1.
        """

        positive = sigmoid(self.decision_function(features))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the positive class when :math:`p(x) > 0.5`.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted labels drawn from ``classes_``.
        """

        scores = self.decision_function(features)
        return self.classes_[(scores > 0.0).astype(int)]

    def _initial_score(self, targets: NDArray[np.float64]) -> float:
        rate = float(targets.mean())
        return float(np.log(rate / (1.0 - rate)))

    def _residuals(
        self, targets: NDArray[np.float64], scores: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return targets - sigmoid(scores)

    def _loss(self, targets: NDArray[np.float64], scores: NDArray[np.float64]) -> float:
        # log(1 + e^F) - y F, written stably with logaddexp.
        return float(np.mean(np.logaddexp(0.0, scores) - targets * scores))

    def _update_leaves(
        self,
        tree: DecisionTreeRegressor,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        scores: NDArray[np.float64],
    ) -> None:
        probabilities = sigmoid(scores)
        leaves = tree.apply(features)
        numerator = np.bincount(
            leaves, weights=targets - probabilities, minlength=tree.value_.shape[0]
        )
        denominator = np.bincount(
            leaves,
            weights=probabilities * (1.0 - probabilities),
            minlength=tree.value_.shape[0],
        )
        safe = denominator > 1e-150
        steps = np.zeros_like(numerator)
        steps[safe] = numerator[safe] / denominator[safe]
        values = tree.value_.copy()
        is_leaf = tree.feature_ == -1
        values[is_leaf, 0] = steps[is_leaf]
        tree.value_ = values