# Algorithms

- [`student/`](student/README.md): the ten student-implemented algorithms used
  in this project (linear and logistic regression, k-nearest neighbors, CART,
  random forest, gradient boosting, neural network, PCA, k-means, DBSCAN).
- `registry.py`: maps names such as `"student_kmeans"` to classes, so notebooks
  create models with `create_student_algorithm(name, **params)`.
- `baselines.py`, `linear.py`: simple baselines and a batch-gradient linear
  regressor supplied by the course template, kept for the template's own tests.

scikit-learn estimators are used only as trusted references, in the tests and
in Section 6 of each notebook; they are never presented as student
implementations.
