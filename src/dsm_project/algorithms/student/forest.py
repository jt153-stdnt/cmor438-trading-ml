"""Student random forests built from the student CART trees."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.linear import _as_feature_matrix
from dsm_project.algorithms.student.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)


class _ForestBase(BaseEstimator):
    """Shared bootstrap training and validation for both forests."""

    _tree_class: type

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state

    def _fit_trees(self, features: NDArray[np.float64], targets: NDArray) -> None:
        """Fit ``n_estimators`` trees, each on its own bootstrap sample."""

        if (
            not isinstance(self.n_estimators, (int, np.integer))
            or isinstance(self.n_estimators, bool)
            or self.n_estimators < 1
        ):
            raise ValueError("n_estimators must be a positive integer")
        if not isinstance(self.bootstrap, (bool, np.bool_)):
            raise ValueError("bootstrap must be True or False")

        rng = np.random.default_rng(self.random_state)
        sample_count = features.shape[0]
        trees = []
        for _ in range(self.n_estimators):
            tree_seed = int(rng.integers(2**32))
            if self.bootstrap:
                rows = rng.integers(0, sample_count, size=sample_count)
            else:
                rows = np.arange(sample_count)
            tree = self._tree_class(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=tree_seed,
            )
            tree.fit(features[rows], targets[rows])
            trees.append(tree)

        self.estimators_ = trees
        importances = np.mean([tree.feature_importances_ for tree in trees], axis=0)
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        self.n_features_in_ = features.shape[1]

    def _check_fitted(self, features: ArrayLike) -> NDArray[np.float64]:
        """Raise if unfitted; return the validated feature matrix."""

        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before predict")
        array = _as_feature_matrix(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} features, got {array.shape[1]}"
            )
        return array


class RandomForestRegressor(RegressorMixin, _ForestBase):
    r"""Random forest that averages bootstrapped CART regression trees.

    Tree :math:`b` is grown on a bootstrap sample (``n`` rows drawn with
    replacement) and examines only ``max_features`` random features at each
    split. The forest predicts the average of the trees,

    .. math::

        \hat{y}(x) = \frac{1}{B} \sum_{b=1}^{B} \hat{y}_b(x) .

    Averaging many decorrelated trees keeps their low bias while cutting the
    variance that makes a single deep tree overfit.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees :math:`B`.
    max_depth : int or None, default=None
        Maximum depth of each tree.
    min_samples_split : int, default=2
        Minimum rows a node needs before it may be split.
    min_samples_leaf : int, default=1
        Minimum rows each child must keep.
    max_features : {None, "sqrt"} or int or float, default=1.0
        Features examined at each split; see :class:`DecisionTreeRegressor`.
    bootstrap : bool, default=True
        Whether each tree sees a bootstrap sample instead of all rows.
    random_state : int or None, default=None
        Seed that fixes every bootstrap sample and every tree.

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
        The fitted trees.
    feature_importances_ : ndarray of shape (n_features,)
        Tree importances averaged and normalized to sum to 1.
    n_features_in_ : int
        Number of features seen during fitting.
    """

    _tree_class = DecisionTreeRegressor

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = 1.0,
        bootstrap: bool = True,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            random_state=random_state,
        )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the trees on bootstrap samples of the training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        targets : array-like of shape (n_samples,)
            Finite training responses.

        Returns
        -------
        RandomForestRegressor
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
        self._fit_trees(array, target_array)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Average the tree predictions.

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

        array = self._check_fitted(features)
        return np.mean([tree.predict(array) for tree in self.estimators_], axis=0)


class RandomForestClassifier(ClassifierMixin, _ForestBase):
    r"""Random forest that averages bootstrapped CART classification trees.

    Each tree is grown as in :class:`RandomForestRegressor`. The forest's
    class probabilities are the average of the trees' leaf class shares,

    .. math::

        \hat{p}_c(x) = \frac{1}{B} \sum_{b=1}^{B} \hat{p}_{b,c}(x) ,

    and the predicted label is the class with the largest average.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees :math:`B`.
    max_depth : int or None, default=None
        Maximum depth of each tree.
    min_samples_split : int, default=2
        Minimum rows a node needs before it may be split.
    min_samples_leaf : int, default=1
        Minimum rows each child must keep.
    max_features : {None, "sqrt"} or int or float, default="sqrt"
        Features examined at each split; see :class:`DecisionTreeClassifier`.
    bootstrap : bool, default=True
        Whether each tree sees a bootstrap sample instead of all rows.
    random_state : int or None, default=None
        Seed that fixes every bootstrap sample and every tree.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
    estimators_ : list of DecisionTreeClassifier
        The fitted trees, trained on integer class codes.
    feature_importances_ : ndarray of shape (n_features,)
        Tree importances averaged and normalized to sum to 1.
    n_features_in_ : int
        Number of features seen during fitting.

    Notes
    -----
    A bootstrap sample can miss a rare class. Trees are therefore trained on
    class codes ``0, ..., n_classes - 1`` and their probabilities are placed
    into the matching columns, so a missing class simply gets 0 from that tree.
    """

    _tree_class = DecisionTreeClassifier

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        """Fit the trees on bootstrap samples of the training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        labels : array-like of shape (n_samples,)
            Training labels (any hashable values).

        Returns
        -------
        RandomForestClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the inputs are empty, misaligned,
            or not finite.
        """

        array = _as_feature_matrix(features)
        label_array = np.asarray(labels)
        if label_array.shape != (array.shape[0],):
            raise ValueError("labels must contain one value per observation")
        self.classes_, codes = np.unique(label_array, return_inverse=True)
        self._fit_trees(array, codes)
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Average the trees' class probabilities.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Class probabilities in the order of ``classes_``; rows sum to 1.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        """

        array = self._check_fitted(features)
        probabilities = np.zeros((array.shape[0], self.classes_.size))
        for tree in self.estimators_:
            probabilities[:, tree.classes_] += tree.predict_proba(array)
        return probabilities / len(self.estimators_)

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the class with the largest average probability.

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