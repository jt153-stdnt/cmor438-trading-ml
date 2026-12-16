# Student algorithm implementations

All ten course algorithms for the Treasury rate-volatility monitor, written
from scratch with NumPy. Each module documents its mathematics in NumPy-style
docstrings, validates inputs, rejects use before `fit`, stores fitted state in
attributes ending in `_`, and controls randomness with `random_state`.
scikit-learn is used only as a trusted reference in the tests.

| Module | Classes | Method in one line | Tests |
|---|---|---|---|
| `linear.py` | `GradientDescentLinearRegression` | Least squares by gradient descent on standardized features | `tests/test_student_linear.py` |
| `logistic.py` | `GradientDescentLogisticRegression` | Sigmoid of a linear score; weighted log loss by gradient descent | `tests/test_student_logistic.py` |
| `knn.py` | `KNeighborsRegressor`, `KNeighborsClassifier` | Average or vote of the k nearest standardized training rows | `tests/test_student_knn.py` |
| `trees.py` | `DecisionTreeRegressor`, `DecisionTreeClassifier` | CART: greedy splits minimizing squared error or Gini impurity | `tests/test_student_trees.py` |
| `forest.py` | `RandomForestRegressor`, `RandomForestClassifier` | Average of trees on bootstrap samples with random feature subsets | `tests/test_student_forest.py` |
| `boosting.py` | `GradientBoostingRegressor`, `GradientBoostingClassifier` | Shallow trees fit in sequence to residuals; Newton leaf steps for log loss | `tests/test_student_boosting.py` |
| `neural_net.py` | `MLPRegressor`, `MLPClassifier` | ReLU hidden layers, backpropagation, mini-batch Adam, L2 penalty | `tests/test_student_neural_net.py` |
| `pca.py` | `PCA` | SVD of centered data; components signed so the largest loading is positive | `tests/test_student_pca.py` |
| `kmeans.py` | `KMeans` | Lloyd iterations from k-means++ starts; best of `n_init` restarts | `tests/test_student_kmeans.py` |
| `dbscan.py` | `DBSCAN` | Clusters grown through chains of core points; isolated rows are noise | `tests/test_student_dbscan.py` |

Shared helpers: `linear._as_feature_matrix` (input validation used by every
module) and `logistic.sigmoid` (reused by boosting and the neural network).

Every class is registered in `../registry.py`, so notebooks create models by
name, for example `create_student_algorithm("student_kmeans", n_clusters=3)`.
