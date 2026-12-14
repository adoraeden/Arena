
import numpy as np
import pytest

from arena.intelligence.loss import mean_squared_error
from arena.intelligence.network import FeedForwardNetwork
from arena.intelligence.optimizer import GradientDescent
from arena.intelligence.training import train_step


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
