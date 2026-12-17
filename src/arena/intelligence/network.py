
from dataclasses import dataclass

import numpy as np


@dataclass
class FeedForwardNetwork:
    """Represent a simple feedforward neural network."""

    input_size: int
    hidden_size: int
    output_size: int
    seed: int | None = None

    def __post_init__(self) -> None:
        """Initialize the network's weights and biases."""
        if self.input_size <= 0:
            raise ValueError("Input size must be greater than zero.")

        if self.hidden_size <= 0:
            raise ValueError("Hidden size must be greater than zero.")

        if self.output_size <= 0:
            raise ValueError("Output size must be greater than zero.")

        rng = np.random.default_rng(self.seed)

        # Xavier initialization for input-to-hidden weights.
        input_hidden_limit = np.sqrt(
            6.0 / (self.input_size + self.hidden_size)
        )

        self.weights_input_hidden = rng.uniform(
            -input_hidden_limit,
            input_hidden_limit,
            size=(self.hidden_size, self.input_size),
        )

        self.bias_hidden = np.zeros(self.hidden_size)

        # Xavier initialization for hidden-to-output weights.
        hidden_output_limit = np.sqrt(
            6.0 / (self.hidden_size + self.output_size)
        )

        self.weights_hidden_output = rng.uniform(
            -hidden_output_limit,
            hidden_output_limit,
            size=(self.output_size, self.hidden_size),
        )

        self.bias_output = np.zeros(self.output_size)

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Process input values and return the network's outputs."""
        predictions, _ = self.forward_with_cache(inputs)

        return predictions

    def forward_with_cache(
        self,
        inputs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return predictions and hidden values from a forward pass."""
        inputs = np.asarray(inputs, dtype=float)

        if inputs.shape != (self.input_size,):
            raise ValueError(
                f"Expected {self.input_size} input values, "
                f"received shape {inputs.shape}."
            )

        hidden_values = np.tanh(
            self.weights_input_hidden @ inputs + self.bias_hidden
        )

        output_values = np.tanh(
            self.weights_hidden_output @ hidden_values + self.bias_output
        )

        return output_values, hidden_values
