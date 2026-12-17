
import numpy as np
import pytest

from arena.intelligence.loss import mean_squared_error
from arena.intelligence.network import FeedForwardNetwork
from arena.intelligence.optimizer import GradientDescent
from arena.intelligence.training import evaluate, train, train_step


def create_network() -> FeedForwardNetwork:
    """Create a small network with known parameter values."""
    network = FeedForwardNetwork(2, 2, 1, seed=42)

    network.weights_input_hidden = np.array([
        [0.2, -0.1],
        [0.4, 0.3],
    ])
    network.bias_hidden = np.array([0.05, -0.02])

    network.weights_hidden_output = np.array([
        [0.3, -0.2],
    ])
    network.bias_output = np.array([0.1])

    return network


def test_train_step_reduces_loss() -> None:
    network = create_network()
    optimizer = GradientDescent(learning_rate=0.1)

    inputs = np.array([0.6, -0.4])
    targets = np.array([0.7])

    initial_predictions = network.forward(inputs)
    initial_loss = mean_squared_error(
        initial_predictions,
        targets,
    )

    reported_loss = train_step(
        network,
        inputs,
        targets,
        optimizer,
    )

    updated_predictions = network.forward(inputs)
    updated_loss = mean_squared_error(
        updated_predictions,
        targets,
    )

    assert reported_loss == pytest.approx(initial_loss)
    assert updated_loss < initial_loss


def test_train_step_rejects_incorrect_target_shape() -> None:
    network = create_network()
    optimizer = GradientDescent(learning_rate=0.1)

    inputs = np.array([0.6, -0.4])
    targets = np.array([0.7, 0.2])

    original_weights_input_hidden = (
        network.weights_input_hidden.copy()
    )
    original_bias_hidden = network.bias_hidden.copy()
    original_weights_hidden_output = (
        network.weights_hidden_output.copy()
    )
    original_bias_output = network.bias_output.copy()

    with pytest.raises(ValueError, match="same shape"):
        train_step(network, inputs, targets, optimizer)

    assert np.array_equal(
        network.weights_input_hidden,
        original_weights_input_hidden,
    )
    assert np.array_equal(network.bias_hidden, original_bias_hidden)
    assert np.array_equal(
        network.weights_hidden_output,
        original_weights_hidden_output,
    )
    assert np.array_equal(network.bias_output, original_bias_output)


def test_train_step_rejects_incorrect_input_shape() -> None:
    network = create_network()
    optimizer = GradientDescent(learning_rate=0.1)

    with pytest.raises(ValueError, match="Expected 2 input values"):
        train_step(
            network,
            np.array([0.6]),
            np.array([0.7]),
            optimizer,
        )


def test_train_reduces_loss_across_epochs() -> None:
    network = FeedForwardNetwork(2, 2, 1, seed=42)
    optimizer = GradientDescent(learning_rate=0.1)

    inputs = np.array([
        [0.0, 0.0],
        [0.2, 0.1],
        [-0.2, 0.2],
        [0.5, -0.5],
    ])

    targets = np.array([
        [0.0],
        [0.1],
        [-0.4],
        [0.8],
    ])

    initial_losses = []

    for sample_inputs, sample_targets in zip(
        inputs,
        targets,
        strict=True,
    ):
        predictions = network.forward(sample_inputs)

        initial_losses.append(
            mean_squared_error(predictions, sample_targets)
        )

    initial_loss = float(np.mean(initial_losses))

    loss_history = train(
        network,
        inputs,
        targets,
        optimizer,
        epochs=100,
    )

    assert len(loss_history) == 100
    assert loss_history[-1] < initial_loss
    assert loss_history[-1] < loss_history[0]


def test_train_returns_one_loss_per_epoch() -> None:
    network = FeedForwardNetwork(2, 2, 1, seed=42)
    optimizer = GradientDescent(learning_rate=0.1)

    inputs = np.array([[0.2, 0.1], [0.5, -0.5]])
    targets = np.array([[0.1], [0.8]])

    loss_history = train(
        network,
        inputs,
        targets,
        optimizer,
        epochs=5,
    )

    assert len(loss_history) == 5
    assert all(np.isfinite(loss) for loss in loss_history)


def test_train_rejects_mismatched_example_counts() -> None:
    network = FeedForwardNetwork(2, 2, 1, seed=42)
    optimizer = GradientDescent(learning_rate=0.1)

    inputs = np.zeros((3, 2))
    targets = np.zeros((2, 1))

    with pytest.raises(ValueError, match="same number of examples"):
        train(network, inputs, targets, optimizer, epochs=5)


@pytest.mark.parametrize("epochs", [0, -1, 1.5, True])
def test_train_rejects_invalid_epochs(epochs: int) -> None:
    network = FeedForwardNetwork(2, 2, 1, seed=42)
    optimizer = GradientDescent(learning_rate=0.1)

    inputs = np.zeros((2, 2))
    targets = np.zeros((2, 1))

    with pytest.raises(ValueError, match="positive integer"):
        train(network, inputs, targets, optimizer, epochs=epochs)


def test_train_rejects_incorrect_feature_count() -> None:
    network = FeedForwardNetwork(2, 2, 1, seed=42)
    optimizer = GradientDescent(learning_rate=0.1)

    inputs = np.zeros((3, 3))
    targets = np.zeros((3, 1))

    with pytest.raises(ValueError, match="input features"):
        train(network, inputs, targets, optimizer, epochs=5)


def test_evaluate_returns_mean_squared_error() -> None:
    network = create_network()

    inputs = np.array([
        [0.6, -0.4],
        [-0.2, 0.5],
    ])

    targets = np.array([
        [0.7],
        [-0.3],
    ])

    predictions = np.array([
        network.forward(sample_inputs)
        for sample_inputs in inputs
    ])

    expected_loss = float(np.mean((predictions - targets) ** 2))

    evaluation_loss = evaluate(network, inputs, targets)

    assert evaluation_loss == pytest.approx(expected_loss)


def test_evaluate_does_not_modify_network_parameters() -> None:
    network = create_network()

    inputs = np.array([
        [0.6, -0.4],
        [-0.2, 0.5],
    ])

    targets = np.array([
        [0.7],
        [-0.3],
    ])

    original_weights_input_hidden = network.weights_input_hidden.copy()
    original_bias_hidden = network.bias_hidden.copy()
    original_weights_hidden_output = network.weights_hidden_output.copy()
    original_bias_output = network.bias_output.copy()

    evaluate(network, inputs, targets)

    assert np.array_equal(
        network.weights_input_hidden,
        original_weights_input_hidden,
    )
    assert np.array_equal(network.bias_hidden, original_bias_hidden)
    assert np.array_equal(
        network.weights_hidden_output,
        original_weights_hidden_output,
    )
    assert np.array_equal(network.bias_output, original_bias_output)


def test_evaluate_rejects_one_dimensional_inputs() -> None:
    network = create_network()

    with pytest.raises(ValueError, match="inputs must be two-dimensional"):
        evaluate(
            network,
            np.array([0.6, -0.4]),
            np.array([[0.7]]),
        )


def test_evaluate_rejects_one_dimensional_targets() -> None:
    network = create_network()

    with pytest.raises(ValueError, match="targets must be two-dimensional"):
        evaluate(
            network,
            np.array([[0.6, -0.4]]),
            np.array([0.7]),
        )


def test_evaluate_rejects_empty_data() -> None:
    network = create_network()

    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate(
            network,
            np.empty((0, 2)),
            np.empty((0, 1)),
        )


def test_evaluate_rejects_mismatched_example_counts() -> None:
    network = create_network()

    with pytest.raises(ValueError, match="same number of examples"):
        evaluate(
            network,
            np.zeros((3, 2)),
            np.zeros((2, 1)),
        )


def test_evaluate_rejects_incorrect_feature_count() -> None:
    network = create_network()

    with pytest.raises(ValueError, match="input features"):
        evaluate(
            network,
            np.zeros((2, 3)),
            np.zeros((2, 1)),
        )


def test_evaluate_rejects_incorrect_target_count() -> None:
    network = create_network()

    with pytest.raises(ValueError, match="target values"):
        evaluate(
            network,
            np.zeros((2, 2)),
            np.zeros((2, 2)),
        )


def test_evaluate_rejects_non_finite_inputs() -> None:
    network = create_network()

    with pytest.raises(ValueError, match="inputs must contain finite values"):
        evaluate(
            network,
            np.array([[np.nan, 0.5]]),
            np.array([[0.7]]),
        )


def test_evaluate_rejects_non_finite_targets() -> None:
    network = create_network()

    with pytest.raises(ValueError, match="targets must contain finite values"):
        evaluate(
            network,
            np.array([[0.6, -0.4]]),
            np.array([[np.inf]]),
        )


def test_weighted_train_step_scales_loss_and_gradients() -> None:
    unweighted_network = create_network()
    weighted_network = create_network()

    inputs = np.array([0.6, -0.4])
    targets = np.array([0.7])

    initial_loss = mean_squared_error(
        unweighted_network.forward(inputs),
        targets,
    )

    train_step(
        unweighted_network,
        inputs,
        targets,
        GradientDescent(learning_rate=0.2),
    )

    weighted_loss = train_step(
        weighted_network,
        inputs,
        targets,
        GradientDescent(learning_rate=0.1),
        sample_weight=2.0,
    )

    assert weighted_loss == pytest.approx(initial_loss * 2)

    assert np.allclose(
        weighted_network.weights_input_hidden,
        unweighted_network.weights_input_hidden,
    )

    assert np.allclose(
        weighted_network.weights_hidden_output,
        unweighted_network.weights_hidden_output,
    )

    assert np.allclose(
        weighted_network.bias_hidden,
        unweighted_network.bias_hidden,
    )

    assert np.allclose(
        weighted_network.bias_output,
        unweighted_network.bias_output,
    )


def test_train_accepts_per_example_weights() -> None:
    network = FeedForwardNetwork(2, 2, 1, seed=42)
    optimizer = GradientDescent(learning_rate=0.1)

    inputs = np.array([
        [0.0, 0.0],
        [0.2, 0.1],
        [-0.2, 0.2],
    ])

    targets = np.array([
        [0.0],
        [0.1],
        [-0.4],
    ])

    sample_weights = np.array([1.0, 2.0, 3.0])

    history = train(
        network,
        inputs,
        targets,
        optimizer,
        epochs=3,
        sample_weights=sample_weights,
    )

    assert len(history) == 3
    assert all(np.isfinite(loss) for loss in history)


def test_train_rejects_incorrect_sample_weight_count() -> None:
    network = FeedForwardNetwork(2, 2, 1, seed=42)

    with pytest.raises(ValueError, match="one weight per example"):
        train(
            network,
            np.zeros((3, 2)),
            np.zeros((3, 1)),
            GradientDescent(),
            epochs=1,
            sample_weights=np.array([1.0, 2.0]),
        )


@pytest.mark.parametrize(
    "sample_weights",
    [
        np.array([1.0, -1.0]),
        np.array([1.0, np.nan]),
        np.array([0.0, 0.0]),
    ],
)
def test_train_rejects_invalid_sample_weights(
    sample_weights: np.ndarray,
) -> None:
    network = FeedForwardNetwork(2, 2, 1, seed=42)

    with pytest.raises(ValueError):
        train(
            network,
            np.zeros((2, 2)),
            np.zeros((2, 1)),
            GradientDescent(),
            epochs=1,
            sample_weights=sample_weights,
        )
