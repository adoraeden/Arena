
import numpy as np
import pytest

from arena.intelligence.network import FeedForwardNetwork


def test_network_initializes_correct_weight_shapes():
    network = FeedForwardNetwork(
        input_size=11,
        hidden_size=16,
        output_size=4,
        seed=42,
    )

    assert network.weights_input_hidden.shape == (16, 11)
    assert network.bias_hidden.shape == (16,)
    assert network.weights_hidden_output.shape == (4, 16)
    assert network.bias_output.shape == (4,)


def test_network_initializes_biases_to_zero():
    network = FeedForwardNetwork(11, 16, 4, seed=42)

    assert np.all(network.bias_hidden == 0)
    assert np.all(network.bias_output == 0)


def test_network_initialization_is_reproducible():
    first = FeedForwardNetwork(11, 16, 4, seed=42)
    second = FeedForwardNetwork(11, 16, 4, seed=42)

    assert np.array_equal(
        first.weights_input_hidden,
        second.weights_input_hidden,
    )

    assert np.array_equal(
        first.weights_hidden_output,
        second.weights_hidden_output,
    )


@pytest.mark.parametrize(
    ("input_size", "hidden_size", "output_size"),
    [
        (0, 16, 4),
        (11, 0, 4),
        (11, 16, 0),
        (-1, 16, 4),
    ],
)
def test_network_rejects_invalid_layer_sizes(
    input_size,
    hidden_size,
    output_size,
):
    with pytest.raises(ValueError):
        FeedForwardNetwork(input_size, hidden_size, output_size)



def test_forward_returns_correct_number_of_outputs():
    network = FeedForwardNetwork(11, 16, 4, seed=42)
    inputs = np.zeros(11)

    outputs = network.forward(inputs)

    assert outputs.shape == (4,)


def test_forward_outputs_are_between_negative_one_and_one():
    network = FeedForwardNetwork(11, 16, 4, seed=42)
    inputs = np.ones(11)

    outputs = network.forward(inputs)

    assert np.all(outputs >= -1)
    assert np.all(outputs <= 1)


def test_forward_is_reproducible():
    first = FeedForwardNetwork(11, 16, 4, seed=42)
    second = FeedForwardNetwork(11, 16, 4, seed=42)
    inputs = np.array([0.2, 0.5, 0.8, 0.1, 0.3, 0.7,
                       0.4, 0.6, 0.9, 0.2, 0.5])

    first_outputs = first.forward(inputs)
    second_outputs = second.forward(inputs)

    assert np.allclose(first_outputs, second_outputs)


def test_forward_rejects_incorrect_input_shape():
    network = FeedForwardNetwork(11, 16, 4, seed=42)
    inputs = np.zeros(10)

    with pytest.raises(ValueError):
        network.forward(inputs)



def test_forward_calculates_expected_output():
    network = FeedForwardNetwork(2, 2, 1, seed=42)

    network.weights_input_hidden = np.array(
        [
            [1.0, -1.0],
            [0.5, 0.5],
        ]
    )
    network.bias_hidden = np.array([0.0, 0.0])

    network.weights_hidden_output = np.array(
        [
            [1.0, -1.0],
        ]
    )
    network.bias_output = np.array([0.0])

    inputs = np.array([1.0, 0.0])

    output = network.forward(inputs)

    expected = np.array([
        np.tanh(np.tanh(1.0) - np.tanh(0.5))
    ])

    assert np.allclose(output, expected)

def test_forward_with_cache_returns_predictions_and_hidden_values() -> None:
    network = FeedForwardNetwork(11, 16, 4, seed=42)
    inputs = np.ones(11)

    predictions, hidden_values = network.forward_with_cache(inputs)

    assert predictions.shape == (4,)
    assert hidden_values.shape == (16,)


def test_forward_matches_predictions_from_forward_with_cache() -> None:
    network = FeedForwardNetwork(11, 16, 4, seed=42)
    inputs = np.ones(11)

    predictions = network.forward(inputs)
    cached_predictions, _ = network.forward_with_cache(inputs)

    assert np.allclose(predictions, cached_predictions)