
from dataclasses import dataclass

import numpy as np

from arena.intelligence.network import FeedForwardNetwork


@dataclass
class NeuralNetworkGenome:
    """Store a neural network's parameters in a flat representation."""

    input_size: int
    hidden_size: int
    output_size: int
    parameters: np.ndarray

    def __post_init__(self) -> None:
        """Validate and copy the genome parameters."""
        if self.input_size <= 0:
            raise ValueError("Input size must be greater than zero.")

        if self.hidden_size <= 0:
            raise ValueError("Hidden size must be greater than zero.")

        if self.output_size <= 0:
            raise ValueError("Output size must be greater than zero.")

        self.parameters = np.asarray(self.parameters, dtype=float).copy()

        if self.parameters.ndim != 1:
            raise ValueError("Genome parameters must be one-dimensional.")

        expected_size = (
            self.hidden_size * self.input_size
            + self.hidden_size
            + self.output_size * self.hidden_size
            + self.output_size
        )

        if self.parameters.size != expected_size:
            raise ValueError(
                f"Expected {expected_size} parameters, "
                f"received {self.parameters.size}."
            )

    @classmethod
    def from_network(
        cls,
        network: FeedForwardNetwork,
    ) -> "NeuralNetworkGenome":
        """Encode a network's weights and biases into one array."""
        parameters = np.concatenate(
            [
                network.weights_input_hidden.ravel(),
                network.bias_hidden.ravel(),
                network.weights_hidden_output.ravel(),
                network.bias_output.ravel(),
            ]
        )

        return cls(
            input_size=network.input_size,
            hidden_size=network.hidden_size,
            output_size=network.output_size,
            parameters=parameters,
        )

    def to_network(self) -> FeedForwardNetwork:
        """Decode the genome into a feedforward neural network."""
        network = FeedForwardNetwork(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            output_size=self.output_size,
        )

        first_end = self.hidden_size * self.input_size
        second_end = first_end + self.hidden_size
        third_end = second_end + self.output_size * self.hidden_size

        network.weights_input_hidden = self.parameters[
            :first_end
        ].reshape(self.hidden_size, self.input_size).copy()

        network.bias_hidden = self.parameters[
            first_end:second_end
        ].copy()

        network.weights_hidden_output = self.parameters[
            second_end:third_end
        ].reshape(self.output_size, self.hidden_size).copy()

        network.bias_output = self.parameters[third_end:].copy()

        return network
