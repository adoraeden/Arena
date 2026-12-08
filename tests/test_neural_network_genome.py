
import numpy as np
import pytest

from arena.intelligence.genome import NeuralNetworkGenome
from arena.intelligence.network import FeedForwardNetwork


def test_genome_encodes_all_network_parameters():
    network = FeedForwardNetwork(11, 16, 4, seed=42)

    genome = NeuralNetworkGenome.from_network(network)

    assert genome.parameters.shape == (260,)


def test_genome_preserves_network_architecture():
    network = FeedForwardNetwork(11, 16, 4, seed=42)

    genome = NeuralNetworkGenome.from_network(network)

    assert genome.input_size == 11
    assert genome.hidden_size == 16
    assert genome.output_size == 4


def test_genome_decodes_parameters_into_original_shapes():
    network = FeedForwardNetwork(11, 16, 4, seed=42)

    genome = NeuralNetworkGenome.from_network(network)
    restored = genome.to_network()

    assert restored.weights_input_hidden.shape == (16, 11)
    assert restored.bias_hidden.shape == (16,)
    assert restored.weights_hidden_output.shape == (4, 16)
    assert restored.bias_output.shape == (4,)


def test_genome_round_trip_preserves_all_parameters():
    network = FeedForwardNetwork(11, 16, 4, seed=42)

    genome = NeuralNetworkGenome.from_network(network)
    restored = genome.to_network()

    assert np.array_equal(
        restored.weights_input_hidden,
        network.weights_input_hidden,
    )
    assert np.array_equal(restored.bias_hidden, network.bias_hidden)
    assert np.array_equal(
        restored.weights_hidden_output,
        network.weights_hidden_output,
    )
    assert np.array_equal(restored.bias_output, network.bias_output)


def test_genome_round_trip_preserves_network_outputs():
    network = FeedForwardNetwork(11, 16, 4, seed=42)
    inputs = np.random.default_rng(10).random(11)

    genome = NeuralNetworkGenome.from_network(network)
    restored = genome.to_network()

    assert np.allclose(
        network.forward(inputs),
        restored.forward(inputs),
    )


def test_genome_rejects_incorrect_parameter_count():
    with pytest.raises(ValueError):
        NeuralNetworkGenome(
            input_size=2,
            hidden_size=2,
            output_size=1,
            parameters=np.zeros(5),
        )


def test_genome_rejects_multidimensional_parameters():
    with pytest.raises(ValueError):
        NeuralNetworkGenome(
            input_size=2,
            hidden_size=2,
            output_size=1,
            parameters=np.zeros((2, 3)),
        )


@pytest.mark.parametrize(
    ("input_size", "hidden_size", "output_size"),
    [
        (0, 2, 1),
        (2, 0, 1),
        (2, 2, 0),
    ],
)
def test_genome_rejects_invalid_architecture(
    input_size,
    hidden_size,
    output_size,
):
    with pytest.raises(ValueError):
        NeuralNetworkGenome(
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=output_size,
            parameters=np.zeros(1),
        )
