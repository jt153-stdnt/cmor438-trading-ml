# Team ownership and integration

## Participants

- `jt153-stdnt` (single author)

## Shared core

This is a solo project, so every component, decision, and review is owned by
`jt153-stdnt`. Each change went through its own issue, feature branch, and pull
request with a written self-review and green CI before merging into `main`.

## Individual vertical slices

| Component | Need it serves | Main files | Tests | Pull requests |
|---|---|---|---|---|
| Product and data contract | Define the user, decisions, and data boundary | `docs/PRODUCT_CONTRACT.md`, `docs/DATASET_CARD.md`, `docs/decisions/0001-project-scope.md` | – | #8 |
| Treasury data adapter | Load, validate, and build features and targets from FRED yields | `data/treasury.py`, `configs/treasury*.toml`, CI fixture | `test_treasury_adapter.py` | #10, #26 |
| Time-ordered splits | Leakage-safe train / validation / test with gaps | `data/splits.py` | `test_splits.py` | #13, #28 |
| Linear and logistic regression | Forecast and alert baselines with interpretable weights | `student/linear.py`, `student/logistic.py` | `test_student_linear.py`, `test_student_logistic.py` | #15, #17, #29 |
| k-nearest neighbors | Nonparametric comparison | `student/knn.py` | `test_student_knn.py` | #19, #30 |
| Trees, random forest, gradient boosting | Nonlinear and ensemble models | `student/trees.py`, `forest.py`, `boosting.py` | `test_student_trees.py`, `_forest.py`, `_boosting.py` | #21, #23, #25, #31, #32 |
| Neural network | Flexible nonlinear model | `student/neural_net.py` | `test_student_neural_net.py` | #34 |
| PCA, k-means, DBSCAN | Yield-curve factors and market regimes | `student/pca.py`, `kmeans.py`, `dbscan.py` | `test_student_pca.py`, `_kmeans.py`, `_dbscan.py` | #36, #39, #40 |
| Temporal evaluation | Block-bootstrap uncertainty and threshold choice | `evaluation/temporal.py` | `test_temporal_evaluation.py` | #42 |
| Case-study notebooks and docs | Answer the three project questions | `notebooks/01–05`, `README.md` | `test_project_notebooks.py` | #44, #46, #48 |

## Integration and conflict history

Early algorithm pull requests were stacked: each branch was opened against the
previous feature branch instead of `main`, so merging them left `main` without
the later algorithms. This was fixed with pull requests #28–#32, which merged
each stacked branch into `main` in order, with CI green at every step. All
later work was branched from and merged directly into `main`.

## Maintenance responsibility

`jt153-stdnt` investigates defects in every component through final review.
