"""Student CART decision trees for regression and classification."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.linear import _as_feature_matrix

LEAF = -1


class _TreeBase(BaseEstimator):
    """Shared CART growing, storage, and traversal for both trees."""

    def __init__(
        self,
        *,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        random_state: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _node_value(self, targets: NDArray) -> NDArray[np.float64]:
        """Return what a leaf holding these targets predicts."""

        raise NotImplementedError

    def _impurity(self, targets: NDArray) -> float:
        """Return the impurity of a node holding these targets."""

        raise NotImplementedError

    def _best_split_for_feature(
        self, column: NDArray[np.float64], targets: NDArray
    ) -> tuple[float, float] | None:
        """Return (summed child impurity, threshold) of the best split, if any."""

        raise NotImplementedError

    def _grow(self, features: NDArray[np.float64], targets: NDArray) -> None:
        """Grow the tree depth-first and store it in flat arrays."""

        self._validate_parameters()
        sample_count, feature_count = features.shape
        features_per_split = self._resolve_max_features(feature_count)
        rng = np.random.default_rng(self.random_state)

        feature_of: list[int] = []
        threshold_of: list[float] = []
        left_of: list[int] = []
        right_of: list[int] = []
        value_of: list[NDArray[np.float64]] = []
        samples_of: list[int] = []
        impurity_of: list[float] = []
        importances = np.zeros(feature_count)

        def new_node(rows: NDArray[np.intp]) -> int:
            feature_of.append(LEAF)
            threshold_of.append(np.nan)
            left_of.append(LEAF)
            right_of.append(LEAF)
            value_of.append(self._node_value(targets[rows]))
            samples_of.append(rows.size)
            impurity_of.append(self._impurity(targets[rows]))
            return len(feature_of) - 1

        all_rows = np.arange(sample_count)
        stack = [(new_node(all_rows), all_rows, 0)]
        while stack:
            node, rows, depth = stack.pop()
            node_impurity = impurity_of[node]
            if (
                (self.max_depth is not None and depth >= self.max_depth)
                or rows.size < self.min_samples_split
                or rows.size < 2 * self.min_samples_leaf
                or node_impurity <= 0.0
            ):
                continue

            candidates = np.arange(feature_count)
            if features_per_split < feature_count:
                candidates = np.sort(
                    rng.choice(feature_count, features_per_split, replace=False)
                )

            best = None  # (summed child impurity, feature, threshold)
            for feature in candidates:
                found = self._best_split_for_feature(
                    features[rows, feature], targets[rows]
                )
                if found is not None and (best is None or found[0] < best[0]):
                    best = (found[0], int(feature), found[1])
            if best is None:
                continue

            child_impurity_sum, feature, threshold = best
            goes_left = features[rows, feature] <= threshold
            left_rows, right_rows = rows[goes_left], rows[~goes_left]
            importances[feature] += rows.size * node_impurity - child_impurity_sum

            feature_of[node] = feature
            threshold_of[node] = threshold
            left = new_node(left_rows)
            right = new_node(right_rows)
            left_of[node], right_of[node] = left, right
            stack.append((right, right_rows, depth + 1))
            stack.append((left, left_rows, depth + 1))

        self.feature_ = np.asarray(feature_of, dtype=np.intp)
        self.threshold_ = np.asarray(threshold_of, dtype=float)
        self.children_left_ = np.asarray(left_of, dtype=np.intp)
        self.children_right_ = np.asarray(right_of, dtype=np.intp)
        self.value_ = np.vstack(value_of)
        self.n_node_samples_ = np.asarray(samples_of, dtype=np.intp)
        self.impurity_ = np.asarray(impurity_of, dtype=float)
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        self.n_features_in_ = feature_count

    def apply(self, features: ArrayLike) -> NDArray[np.intp]:
        """Return the leaf index that each row lands in.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples,)
            Node index of the leaf reached by each row.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If the inputs have the wrong shape or are not finite.
        """

        if not hasattr(self, "feature_"):
            raise RuntimeError("fit must be called before predict")
        array = _as_feature_matrix(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} features, got {array.shape[1]}"
            )
        nodes = np.zeros(array.shape[0], dtype=np.intp)
        active = self.feature_[nodes] != LEAF
        while active.any():
            rows = np.flatnonzero(active)
            current = nodes[rows]
            goes_left = array[rows, self.feature_[current]] <= self.threshold_[current]
            nodes[rows] = np.where(
                goes_left, self.children_left_[current], self.children_right_[current]
            )
            active = self.feature_[nodes] != LEAF
        return nodes

    def get_depth(self) -> int:
        """Return the number of splits on the longest root-to-leaf path."""

        if not hasattr(self, "feature_"):
            raise RuntimeError("fit must be called before get_depth")
        depth = np.zeros(self.feature_.size, dtype=int)
        for node in range(self.feature_.size):
            if self.feature_[node] != LEAF:
                depth[self.children_left_[node]] = depth[node] + 1
                depth[self.children_right_[node]] = depth[node] + 1
        return int(depth.max())

    def get_n_leaves(self) -> int:
        """Return the number of leaves."""

        if not hasattr(self, "feature_"):
            raise RuntimeError("fit must be called before get_n_leaves")
        return int((self.feature_ == LEAF).sum())

    def _resolve_max_features(self, feature_count: int) -> int:
        setting = self.max_features
        if setting is None:
            return feature_count
        if setting == "sqrt":
            return max(1, int(np.sqrt(feature_count)))
        if isinstance(setting, (int, np.integer)) and not isinstance(setting, bool):
            if not 1 <= setting <= feature_count:
                raise ValueError("max_features must be between 1 and n_features")
            return int(setting)
        if isinstance(setting, float) and 0.0 < setting <= 1.0:
            return max(1, int(setting * feature_count))
        raise ValueError(
            'max_features must be None, "sqrt", an int, or a float in (0, 1]'
        )

    def _validate_parameters(self) -> None:
        if self.max_depth is not None and (
            not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 0
        ):
            raise ValueError("max_depth must be None or a nonnegative integer")
        if (
            not isinstance(self.min_samples_split, (int, np.integer))
            or self.min_samples_split < 2
        ):
            raise ValueError("min_samples_split must be an integer of at least 2")
        if (
            not isinstance(self.min_samples_leaf, (int, np.integer))
            or self.min_samples_leaf < 1
        ):
            raise ValueError("min_samples_leaf must be a positive integer")


def _valid_split_positions(
    sorted_column: NDArray[np.float64], min_samples_leaf: int
) -> NDArray[np.intp]:
    """Positions i where sorted rows [0, i] go left and the rest go right.

    A split is valid only between two different values, and only if both
    sides keep at least ``min_samples_leaf`` rows.
    """

    count = sorted_column.size
    positions = np.arange(count - 1)
    differs = sorted_column[1:] > sorted_column[:-1]
    left_sizes = positions + 1
    enough = (left_sizes >= min_samples_leaf) & (count - left_sizes >= min_samples_leaf)
    return positions[differs & enough]


class DecisionTreeRegressor(RegressorMixin, _TreeBase):
    r"""CART regression tree that splits to reduce squared error.

    Each internal node sends a row left when :math:`x_j \le t` and right
    otherwise. At every node the split :math:`(j, t)` minimizes the summed
    squared error of the two children,

    .. math::

        \sum_{i \in L} (y_i - \bar{y}_L)^2 + \sum_{i \in R} (y_i - \bar{y}_R)^2 ,

    with the threshold placed halfway between neighboring distinct values.
    A leaf predicts the mean target of its training rows.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum depth; ``None`` grows until another stopping rule applies.
    min_samples_split : int, default=2
        Minimum rows a node needs before it may be split.
    min_samples_leaf : int, default=1
        Minimum rows each child must keep.
    max_features : {None, "sqrt"} or int or float, default=None
        Number of features examined at each split; fewer than all makes the
        tree randomized (as used by a random forest).
    random_state : int or None, default=None
        Seed for choosing features when ``max_features`` is below the total.

    Attributes
    ----------
    feature_, threshold_ : ndarray of shape (n_nodes,)
        Split feature and threshold per node (-1 and NaN at leaves).
    children_left_, children_right_ : ndarray of shape (n_nodes,)
        Child node indices (-1 at leaves).
    value_ : ndarray of shape (n_nodes, 1)
        Mean training target of each node.
    n_node_samples_ : ndarray of shape (n_nodes,)
        Training rows reaching each node.
    impurity_ : ndarray of shape (n_nodes,)
        Mean squared error of each node.
    feature_importances_ : ndarray of shape (n_features,)
        Total impurity reduction per feature, normalized to sum to 1.
    n_features_in_ : int
        Number of features seen during fitting.

    Notes
    -----
    Equal improvements are broken by the lower feature index, then the lower
    threshold, so a fixed ``random_state`` always gives the same tree.
    """

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow the tree on training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        targets : array-like of shape (n_samples,)
            Finite training responses.

        Returns
        -------
        DecisionTreeRegressor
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
        self._grow(array, target_array)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict the mean target of the leaf each row reaches.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted responses.
        """

        leaves = self.apply(features)
        return self.value_[leaves, 0]

    def _node_value(self, targets: NDArray) -> NDArray[np.float64]:
        return np.array([targets.mean()])

    def _impurity(self, targets: NDArray) -> float:
        return float(targets.var())

    def _best_split_for_feature(
        self, column: NDArray[np.float64], targets: NDArray
    ) -> tuple[float, float] | None:
        order = np.argsort(column, kind="stable")
        values, sorted_targets = column[order], targets[order]
        positions = _valid_split_positions(values, self.min_samples_leaf)
        if positions.size == 0:
            return None

        # Running sums give every candidate split's squared error at once.
        count = sorted_targets.size
        sums = np.cumsum(sorted_targets)
        squares = np.cumsum(sorted_targets**2)
        left_n = positions + 1.0
        right_n = count - left_n
        left_sse = squares[positions] - sums[positions] ** 2 / left_n
        right_sum = sums[-1] - sums[positions]
        right_sse = (squares[-1] - squares[positions]) - right_sum**2 / right_n
        child_sse = left_sse + right_sse

        best = int(np.argmin(child_sse))
        position = positions[best]
        threshold = (values[position] + values[position + 1]) / 2.0
        return float(child_sse[best]), float(threshold)


class DecisionTreeClassifier(ClassifierMixin, _TreeBase):
    r"""CART classification tree that splits to reduce Gini impurity.

    The Gini impurity of a node with class shares :math:`p_c` is
    :math:`G = 1 - \sum_c p_c^2`, the chance two random rows from the node
    disagree. Each split :math:`(j, t)` minimizes the size-weighted child
    impurity

    .. math::

        n_L \, G(L) + n_R \, G(R) ,

    and a leaf predicts the class shares of its training rows.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum depth; ``None`` grows until another stopping rule applies.
    min_samples_split : int, default=2
        Minimum rows a node needs before it may be split.
    min_samples_leaf : int, default=1
        Minimum rows each child must keep.
    max_features : {None, "sqrt"} or int or float, default=None
        Number of features examined at each split.
    random_state : int or None, default=None
        Seed for choosing features when ``max_features`` is below the total.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
    feature_, threshold_ : ndarray of shape (n_nodes,)
        Split feature and threshold per node (-1 and NaN at leaves).
    children_left_, children_right_ : ndarray of shape (n_nodes,)
        Child node indices (-1 at leaves).
    value_ : ndarray of shape (n_nodes, n_classes)
        Class shares of each node's training rows.
    n_node_samples_ : ndarray of shape (n_nodes,)
        Training rows reaching each node.
    impurity_ : ndarray of shape (n_nodes,)
        Gini impurity of each node.
    feature_importances_ : ndarray of shape (n_features,)
        Total impurity reduction per feature, normalized to sum to 1.
    n_features_in_ : int
        Number of features seen during fitting.

    Notes
    -----
    Ties are broken as in :class:`DecisionTreeRegressor`; equal class shares
    at prediction go to the class that sorts first.
    """

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        """Grow the tree on training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training inputs.
        labels : array-like of shape (n_samples,)
            Training labels (any hashable values).

        Returns
        -------
        DecisionTreeClassifier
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
        self._grow(array, codes)
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the class shares of the leaf each row reaches.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite inputs with the same columns used in fitting.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Class probabilities in the order of ``classes_``; rows sum to 1.
        """

        leaves = self.apply(features)
        return self.value_[leaves]

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the class with the largest share in each row's leaf.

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

    def _node_value(self, targets: NDArray) -> NDArray[np.float64]:
        counts = np.bincount(targets, minlength=self.classes_.size)
        return counts / counts.sum()

    def _impurity(self, targets: NDArray) -> float:
        shares = self._node_value(targets)
        return float(1.0 - shares @ shares)

    def _best_split_for_feature(
        self, column: NDArray[np.float64], targets: NDArray
    ) -> tuple[float, float] | None:
        order = np.argsort(column, kind="stable")
        values, sorted_codes = column[order], targets[order]
        positions = _valid_split_positions(values, self.min_samples_leaf)
        if positions.size == 0:
            return None

        # Running class counts give every candidate split's Gini at once.
        count = sorted_codes.size
        one_hot = np.eye(self.classes_.size)[sorted_codes]
        left_counts = np.cumsum(one_hot, axis=0)[positions]
        right_counts = one_hot.sum(axis=0) - left_counts
        left_n = positions + 1.0
        right_n = count - left_n
        left_impurity = left_n - (left_counts**2).sum(axis=1) / left_n
        right_impurity = right_n - (right_counts**2).sum(axis=1) / right_n
        child_impurity = left_impurity + right_impurity

        best = int(np.argmin(child_impurity))
        position = positions[best]
        threshold = (values[position] + values[position + 1]) / 2.0
        return float(child_impurity[best]), float(threshold)