"""Tests for the student multilayer perceptrons."""

import numpy as np
import pytest
from sklearn import neural_network as sk_neural_network

from dsm_project.algorithms.student.neural_net import MLPClassifier, MLPRegressor


def make_regression(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A smooth nonlinear target that a straight line cannot fit."""

    rng = np.random.default_rng(seed)
    features = rng.normal(size=(400, 2))
    targets = np.sin(2.0 * features[:, 0]) + features[:, 1] ** 2
    return features, targets + rng.normal(0.0, 0.1, 400)


def make_xor() -> tuple[np.ndarray, np.ndarray]:
    features = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]] * 25)
    labels = np.array([0, 1, 1, 0] * 25)
    return features, labels


def numerical_gradient_error(model, inputs, targets) -> float:
    """Largest gap between backpropagation and finite-difference gradients."""

    _, weight_grads, bias_grads = model._loss_and_gradients(inputs, targets)
    worst = 0.0
    step = 1e-6
    for values, analytic in zip(
        [*model.coefs_, *model.intercepts_], [*weight_grads, *bias_grads], strict=True
    ):
        for index in np.ndindex(values.shape):
            original = values[index]
            values[index] = original + step
            loss_up = model._loss_and_gradients(inputs, targets)[0]
            values[index] = original - step
            loss_down = model._loss_and_gradients(inputs, targets)[0]
            values[index] = original
            numerical = (loss_up - loss_down) / (2 * step)
            worst = max(worst, abs(numerical - analytic[index]))
    return worst


def test_backpropagation_matches_numerical_gradients_for_regression() -> None:
    features, targets = make_regression()
    model = MLPRegressor(hidden_layer_sizes=(5, 3), alpha=0.3, max_epochs=1)
    model.set_params(random_state=1).fit(features[:30], targets[:30])
    inputs = (features[:30] - model.x_mean_) / model.x_scale_
    standardized = ((targets[:30] - model.y_mean_) / model.y_scale_)[:, None]

    assert numerical_gradient_error(model, inputs, standardized) < 1e-7


@pytest.mark.parametrize("class_count", [2, 3])
def test_backpropagation_matches_numerical_gradients_for_classification(
    class_count,
) -> None:
    features, _ = make_regression()
    labels = np.arange(30) % class_count
    model = MLPClassifier(hidden_layer_sizes=(4,), alpha=0.3, max_epochs=1)
    model.set_params(random_state=1).fit(features[:30], labels)
    inputs = (features[:30] - model.x_mean_) / model.x_scale_
    if class_count == 2:
        targets = labels[:, None].astype(float)
    else:
        targets = np.eye(class_count)[labels]

    assert numerical_gradient_error(model, inputs, targets) < 1e-7


def test_hand_computed_forward_pass() -> None:
    model = MLPRegressor(hidden_layer_sizes=(2,), max_epochs=1)
    model.fit([[0.0, 1.0], [1.0, 0.0]], [0.0, 1.0])
    # Replace the learned state with numbers we can follow by hand.
    model.x_mean_, model.x_scale_ = np.zeros(2), np.ones(2)
    model.y_mean_, model.y_scale_ = 0.0, 1.0
    model.coefs_ = [np.array([[1.0, -1.0], [2.0, 1.0]]), np.array([[1.0], [-2.0]])]
    model.intercepts_ = [np.zeros(2), np.array([0.5])]

    # x = [1, 2]:  hidden = ReLU([5, 1]) = [5, 1];  output = 5 - 2 + 0.5 = 3.5
    # x = [-1, 0]: hidden = ReLU([-1, 1]) = [0, 1]; output = 0 - 2 + 0.5 = -1.5
    np.testing.assert_allclose(model.predict([[1.0, 2.0], [-1.0, 0.0]]), [3.5, -1.5])


def test_training_loss_decreases_and_stops_early() -> None:
    features, targets = make_regression()

    model = MLPRegressor(learning_rate=0.01, max_epochs=500, random_state=0)
    model.fit(features, targets)

    assert model.loss_curve_[-1] < 0.2 * model.loss_curve_[0]
    assert model.n_epochs_ == model.loss_curve_.size < 500


def test_hidden_layer_learns_xor_but_logistic_regression_cannot() -> None:
    features, labels = make_xor()
    settings = {"learning_rate": 0.05, "max_epochs": 500, "random_state": 0}

    network = MLPClassifier(hidden_layer_sizes=(8,), **settings)
    no_hidden = MLPClassifier(hidden_layer_sizes=(), **settings)

    assert network.fit(features, labels).score(features, labels) == 1.0
    assert no_hidden.fit(features, labels).score(features, labels) <= 0.75


def test_no_hidden_layers_matches_least_squares() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(200, 3))
    targets = features @ [3.0, -2.0, 0.5] + 1.0 + rng.normal(0.0, 0.1, 200)

    model = MLPRegressor(
        hidden_layer_sizes=(),
        learning_rate=0.01,
        max_epochs=2000,
        batch_size=200,
        alpha=0.0,
        tolerance=0.0,
        random_state=0,
    )
    model.fit(features, targets)
    design = np.column_stack([features, np.ones(200)])
    solution, *_ = np.linalg.lstsq(design, targets, rcond=None)

    np.testing.assert_allclose(model.predict(features), design @ solution, atol=1e-3)


def test_accuracy_is_close_to_sklearn() -> None:
    features, targets = make_regression()
    new_features, new_targets = make_regression(seed=1)

    ours = MLPRegressor(learning_rate=0.01, max_epochs=300, random_state=0)
    trusted = sk_neural_network.MLPRegressor(
        hidden_layer_sizes=(32,), learning_rate_init=0.01, max_iter=300, random_state=0
    )
    ours.fit(features, targets)
    trusted.fit(features, targets)

    # Different initial weights give different networks, so compare quality.
    our_r2 = ours.score(new_features, new_targets)
    trusted_r2 = trusted.score(new_features, new_targets)
    assert our_r2 > 0.9
    assert abs(our_r2 - trusted_r2) < 0.05


def test_probability_contract_with_three_string_classes() -> None:
    features, targets = make_regression()
    names = np.array(["calm", "normal", "high"])[
        np.digitize(targets, np.quantile(targets, [1 / 3, 2 / 3]))
    ]

    model = MLPClassifier(max_epochs=50, random_state=0).fit(features, names)
    probabilities = model.predict_proba(features)

    assert list(model.classes_) == ["calm", "high", "normal"]
    assert probabilities.shape == (len(names), 3)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert set(model.predict(features)) <= {"calm", "high", "normal"}


def test_random_state_makes_training_reproducible() -> None:
    features, targets = make_regression()

    first = MLPRegressor(max_epochs=20, random_state=3).fit(features, targets)
    second = MLPRegressor(max_epochs=20, random_state=3).fit(features, targets)
    other = MLPRegressor(max_epochs=20, random_state=4).fit(features, targets)

    np.testing.assert_array_equal(first.predict(features), second.predict(features))
    assert not np.allclose(first.predict(features), other.predict(features))


@pytest.mark.parametrize("estimator", [MLPRegressor, MLPClassifier])
def test_use_before_fit_is_rejected(estimator) -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        estimator().predict([[1.0]])


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"hidden_layer_sizes": (0,)}, "hidden_layer_sizes"),
        ({"hidden_layer_sizes": 32}, "hidden_layer_sizes"),
        ({"hidden_layer_sizes": (8, 2.5)}, "hidden_layer_sizes"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"learning_rate": np.nan}, "learning_rate"),
        ({"max_epochs": 0}, "max_epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"alpha": -1.0}, "alpha"),
        ({"tolerance": -1.0}, "tolerance"),
    ],
)
def test_invalid_parameters_are_rejected(parameters, message) -> None:
    with pytest.raises(ValueError, match=message):
        MLPRegressor(**parameters).fit([[1.0], [2.0]], [1.0, 2.0])


def test_single_class_labels_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least two classes"):
        MLPClassifier().fit([[1.0], [2.0]], [1, 1])


@pytest.mark.parametrize(
    ("features", "targets", "message"),
    [
        ([1.0, 2.0], [1.0, 2.0], "two-dimensional"),
        ([[1.0], [2.0]], [1.0], "one value per observation"),
        ([[1.0], [np.nan]], [1.0, 2.0], "finite"),
        ([[1.0], [2.0]], [1.0, np.inf], "finite"),
    ],
)
def test_invalid_training_data_is_rejected(features, targets, message) -> None:
    with pytest.raises(ValueError, match=message):
        MLPRegressor().fit(features, targets)


def test_wrong_feature_count_at_prediction_is_rejected() -> None:
    model = MLPClassifier(max_epochs=2).fit([[1.0], [2.0]], [0, 1])

    with pytest.raises(ValueError, match="expected 1 features"):
        model.predict([[1.0, 2.0]])