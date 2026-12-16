# Treasury Rate-Volatility Monitor

**CMOR 438 final project · Judy Tsai · Rice University, Fall 2026**

A tested machine-learning package and five case-study notebooks that answer one
practical question for **rates traders and risk managers**: *using only what is
known at today's close, how volatile will the 10-year U.S. Treasury yield be
over the next month, should we raise a high-volatility alert, and what regime
is the market in?*

Every algorithm is implemented from scratch in `src/dsm_project/algorithms/student/`,
verified against scikit-learn, and evaluated with strictly time-ordered splits
on 40 years of daily Federal Reserve data.

## Key findings

1. **Recent volatility is hard to beat.** Carrying forward last quarter's
   realized volatility forecasts next-month volatility as well as linear
   regression and a neural network, on validation (2013–2019, RMSE ≈ 15 bp/yr)
   and on the sealed test (2020–2026, RMSE ≈ 28.5 bp/yr; paired differences ≈ 0).
   Tree-based models are reliably worse because they cannot forecast below
   the volatility levels they were trained on.
2. **Learned models help with *when to raise an alarm*.** A random forest
   alert caught 73% of high-volatility days in 2020–2026 (balanced accuracy
   0.75 vs 0.71 for a persistence rule and 0.65 for logistic regression).
   Its rank-based scores transfer across volatility regimes better than
   linear models do.
3. **The yield curve has three stable factors and three recurring regimes.**
   PCA recovers level, slope, and curvature (96% of daily variance).
   k-means finds calm-flat, calm-steep, and stressed regimes that, although
   found without labels, separate next-month volatility (85–96 vs 132 bp/yr).
   DBSCAN's outlier days coincide with 1987, 1994, 1998, and 2008.

## Notebooks and the algorithms they use

Each notebook answers one question; read them in order. They are in
[`notebooks/`](notebooks/).

| Notebook | Question | Algorithms (student-implemented) | Task |
|---|---|---|---|
| [01 · Data and baselines](notebooks/01-volatility-data-and-baselines.ipynb) | What do the data support, and what does a free forecast achieve? | Training-mean and persistence baselines; block bootstrap | Regression & classification baselines |
| [02 · Forecasting volatility](notebooks/02-forecasting-volatility.ipynb) | Do learned models beat persistence? | Linear regression, k-nearest neighbors, CART regression tree, random forest, gradient boosting, neural network (MLP) | Regression |
| [03 · High-volatility alerts](notebooks/03-high-volatility-alerts.ipynb) | Can we warn of a turbulent month? | Logistic regression, k-nearest neighbors, CART classification tree, random forest, gradient boosting, neural network (MLP) | Classification |
| [04 · Curve factors and regimes](notebooks/04-yield-curve-factors-and-regimes.ipynb) | What structure exists without labels? | PCA, k-means, DBSCAN | Unsupervised |
| [05 · Final test and decision](notebooks/05-model-selection-and-final-test.ipynb) | Which forecast and alert should ship? | Pre-registered candidates from 02–03 on the sealed 2020–2026 test | Model selection |

## Algorithm implementations

| Algorithm | Class | Source | Tests | Used in |
|---|---|---|---|---|
| Linear regression (gradient descent) | `GradientDescentLinearRegression` | [`linear.py`](src/dsm_project/algorithms/student/linear.py) | `tests/test_student_linear.py` | 02, 05 |
| Logistic regression (gradient descent) | `GradientDescentLogisticRegression` | [`logistic.py`](src/dsm_project/algorithms/student/logistic.py) | `tests/test_student_logistic.py` | 03, 05 |
| k-nearest neighbors | `KNeighborsRegressor`, `KNeighborsClassifier` | [`knn.py`](src/dsm_project/algorithms/student/knn.py) | `tests/test_student_knn.py` | 02, 03 |
| CART decision tree | `DecisionTreeRegressor`, `DecisionTreeClassifier` | [`trees.py`](src/dsm_project/algorithms/student/trees.py) | `tests/test_student_trees.py` | 02, 03 |
| Random forest | `RandomForestRegressor`, `RandomForestClassifier` | [`forest.py`](src/dsm_project/algorithms/student/forest.py) | `tests/test_student_forest.py` | 02, 03, 05 |
| Gradient boosting | `GradientBoostingRegressor`, `GradientBoostingClassifier` | [`boosting.py`](src/dsm_project/algorithms/student/boosting.py) | `tests/test_student_boosting.py` | 02, 03 |
| Neural network (MLP, backpropagation + Adam) | `MLPRegressor`, `MLPClassifier` | [`neural_net.py`](src/dsm_project/algorithms/student/neural_net.py) | `tests/test_student_neural_net.py` | 02, 03, 05 |
| PCA (SVD) | `PCA` | [`pca.py`](src/dsm_project/algorithms/student/pca.py) | `tests/test_student_pca.py` | 04 |
| k-means (k-means++) | `KMeans` | [`kmeans.py`](src/dsm_project/algorithms/student/kmeans.py) | `tests/test_student_kmeans.py` | 04 |
| DBSCAN | `DBSCAN` | [`dbscan.py`](src/dsm_project/algorithms/student/dbscan.py) | `tests/test_student_dbscan.py` | 04 |

All models are registered in [`src/dsm_project/algorithms/registry.py`](src/dsm_project/algorithms/registry.py)
and created in notebooks with `create_student_algorithm(...)`. Each class has
NumPy-style docstrings with its mathematics, type hints, input validation,
explicit fitted attributes (ending in `_`), and a `random_state` where
randomness is involved. Tests cover hand-computed examples, invalid inputs,
use before fit, output shapes, reproducibility, and agreement with
scikit-learn. SVM is not part of the required set and is not implemented.

Supporting package code written for this project:

| Component | Source | Tests |
|---|---|---|
| FRED Treasury data adapter (cleaning, validation, features, targets) | [`data/treasury.py`](src/dsm_project/data/treasury.py) | `tests/test_treasury_adapter.py` |
| Date partitions with leakage gaps; training-only high-vol threshold | [`data/splits.py`](src/dsm_project/data/splits.py) | `tests/test_splits.py` |
| Time-ordered evaluation, block bootstrap, paired comparisons, threshold choice | [`evaluation/temporal.py`](src/dsm_project/evaluation/temporal.py) | `tests/test_temporal_evaluation.py` |

## Data

- **Source:** U.S. Treasury constant-maturity yields (3-month to 10-year),
  Federal Reserve Board H.15 release via FRED (Federal Reserve Bank of
  St. Louis). Public domain.
- **Download** (once, before running the notebooks) and save it as
  `data/local/treasury_yields.csv`:
  `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO,DGS6MO,DGS1,DGS2,DGS3,DGS5,DGS7,DGS10`
- The analysis used the copy retrieved 2026-11-14 (16,923 rows, SHA-256
  `87a53455…`). FRED updates daily, so a later download adds rows and can
  shift results slightly. See [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)
  for the full checksum, field definitions, and limitations.
- `data/local/` is git-ignored. Tests and CI use the small committed fixture
  `data/fixtures/treasury_yields_sample.csv` and never download data.

**Targets.** `vol_fwd_21d`: realized normal volatility of the 10-year yield
over the next 21 trading days (bp per year). `high_vol`: 1 when that exceeds
the 67th percentile of training targets (≈ 102.5 bp/yr).

**Evaluation design.** Time-ordered partitions: train 1985–2012, validation
2013–2019 (all tuning), test 2020–2026 (used once, in notebook 05). The last
21 rows of train and validation are dropped so no target overlaps the next
partition. Uncertainty uses a 63-day moving-block bootstrap, because
neighboring days' targets overlap.

## Repository layout

```text
cmor438-trading-ml/
├── README.md                    project overview (this file)
├── pyproject.toml, uv.lock      declared and locked dependencies
├── configs/
│   ├── treasury.toml            full-data configuration (splits, tasks, metrics)
│   └── treasury_fixture.toml    same configuration for the small CI fixture
├── data/
│   ├── README.md                how to obtain and place the FRED file
│   ├── fixtures/                320-row public sample used by tests and CI
│   └── local/                   full FRED download (git-ignored)
├── src/dsm_project/
│   ├── data/
│   │   ├── treasury.py          FRED adapter: clean, validate, features, targets
│   │   └── splits.py            date partitions, leakage gaps, high-vol label
│   ├── algorithms/
│   │   ├── student/             the 10 algorithm implementations (see its README)
│   │   └── registry.py          name → class registry used by the notebooks
│   └── evaluation/
│       └── temporal.py          time-ordered evaluation, block bootstrap, thresholds
├── tests/                       unit and comparison tests for every module above
├── notebooks/                   case-study notebooks 01–05
├── docs/                        product contract, dataset card, decision record
├── examples/                    course reference notebooks (not part of this project)
└── .github/workflows/           CI: lint, tests, notebook checks on every push and PR
```

Other modules under `src/dsm_project/` (`experiments`, `service`, `monitoring`,
`artifacts`, `cli.py`) come from the course template and are kept so its tests
keep passing; this project's analysis does not depend on them.

## Reproduce

```bash
uv sync --locked
uv run python scripts/setup_project.py     # installs the "DSM Project" notebook kernel
uv run ruff check src tests scripts
uv run pytest -q
```

Then place the FRED file at `data/local/treasury_yields.csv`, open the
repository folder in VS Code, select the **DSM Project** kernel, and run each
notebook from top to bottom. Every random step uses seed 438. Each notebook
runs in under a minute.

## Project documents

- [`docs/PRODUCT_CONTRACT.md`](docs/PRODUCT_CONTRACT.md): user, decisions, and what the product promises
- [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md): provenance, fields, checksum, limitations
- [`docs/decisions/0001-project-scope.md`](docs/decisions/0001-project-scope.md): scope and algorithm-to-question mapping
- [`docs/TEMPLATE_GUIDE.md`](docs/TEMPLATE_GUIDE.md): the original course template instructions

## Limitations and responsible use

Results describe historical associations in U.S. Treasury yields and carry
wide uncertainty in stressed markets. Event-driven shocks (e.g., March 2020)
are not predictable from past yields. The fixed-level high-volatility label
makes alerts rare in calm decades. These outputs are decision support for a
risk manager, not trading advice, and should never be the sole basis for a
trading or risk decision.
