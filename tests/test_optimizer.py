
import numpy as np
import pytest

from arena.intelligence.network import FeedForwardNetwork
from arena.intelligence.optimizer import GradientDescent


def create_network() -> FeedForwardNetwork:
    """Create a network with known parameter values."""
    network = FeedForwardNetwork(2, 2, 1, seed=42)

    network.weights_input_hidden = np.array([
        [0.5, -0.5],
        [1.0, -1.0],
    ])
    network.bias_hidden = np.array([0.1, -0.1])
    network.weights_hidden_output = np.array([
        [0.2, -0.3],
    ])
    network.bias_output = np.array([0.05])

    return network


def test_gradient_descent_updates_all_network_parameters() -> None:
    network = create_network()
    optimizer = GradientDescent(learning_rate=0.1)

    weights_input_hidden_gradients = np.array([
        [0.1, 0.2],
        [-0.1, 0.3],
    ])
    bias_hidden_gradients = np.array([0.2, -0.2])
    weights_hidden_output_gradients = np.array([
        [0.4, -0.5],
    ])
    bias_output_gradients = np.array([0.3])

    optimizer.step(
        network,
        weights_input_hidden_gradients,
        bias_hidden_gradients,
        weights_hidden_output_gradients,
        bias_output_gradients,
    )

    assert np.allclose(
        network.weights_input_hidden,
        [[0.49, -0.52], [1.01, -1.03]],
    )

    assert np.allclose(network.bias_hidden, [0.08, -0.08])

    assert np.allclose(
        network.weights_hidden_output,
        [[0.16, -0.25]],
    )

    assert np.allclose(network.bias_output, [0.02])


def test_gradient_descent_does_not_change_parameters_with_zero_gradients() -> None:
    network = create_network()

    original_weights_input_hidden = network.weights_input_hidden.copy()
    original_bias_hidden = network.bias_hidden.copy()
    original_weights_hidden_output = network.weights_hidden_output.copy()
    original_bias_output = network.bias_output.copy()

    optimizer = GradientDescent(learning_rate=0.1)

    optimizer.step(
        network,
        np.zeros((2, 2)),
        np.zeros(2),
        np.zeros((1, 2)),
        np.zeros(1),
    )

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


def test_gradient_descent_rejects_invalid_learning_rate() -> None:
    with pytest.raises(ValueError, match="finite positive"):
        GradientDescent(learning_rate=0.0)


@pytest.mark.parametrize(
    "learning_rate",
    [-0.1, np.nan, np.inf, -np.inf],
)
def test_gradient_descent_rejects_non_positive_or_non_finite_rates(
    learning_rate: float,
) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        GradientDescent(learning_rate=learning_rate)


def test_gradient_descent_rejects_incorrect_gradient_shape() -> None:
    network = create_network()
    original_weights = network.weights_input_hidden.copy()

    optimizer = GradientDescent(learning_rate=0.1)

    with pytest.raises(ValueError, match="must have shape"):
        optimizer.step(
            network,
            np.zeros((2, 3)),
            np.zeros(2),
            np.zeros((1, 2)),
            np.zeros(1),
        )

    assert np.array_equal(network.weights_input_hidden, original_weights)


def test_gradient_descent_rejects_non_finite_gradients() -> None:
    network = create_network()
    original_weights = network.weights_input_hidden.copy()

    optimizer = GradientDescent(learning_rate=0.1)

    invalid_gradients = np.zeros((2, 2))
    invalid_gradients[0, 0] = np.nan

    with pytest.raises(ValueError, match="finite values"):
        optimizer.step(
            network,
            invalid_gradients,
            np.zeros(2),
            np.zeros((1, 2)),
            np.zeros(1),
        )

    assert np.array_equal(network.weights_input_hidden, original_weights)
