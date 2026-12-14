
from dataclasses import dataclass

import numpy as np

from arena.intelligence.network import FeedForwardNetwork


@dataclass
class GradientDescent:
    """Update neural network parameters using gradient descent."""

    learning_rate: float = 0.01

    def __post_init__(self) -> None:
        """Validate the learning rate."""
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError(
                "Learning rate must be a finite positive number."
            )

    def step(
        self,
        network: FeedForwardNetwork,
        weights_input_hidden_gradients: np.ndarray,
        bias_hidden_gradients: np.ndarray,
        weights_hidden_output_gradients: np.ndarray,
        bias_output_gradients: np.ndarray,
    ) -> None:
        """Apply one gradient descent update to all network parameters."""
        parameters_and_gradients = (
            (
                network.weights_input_hidden,
                weights_input_hidden_gradients,
                "Input-to-hidden weights",
            ),
            (
                network.bias_hidden,
                bias_hidden_gradients,
                "Hidden biases",
            ),
            (
                network.weights_hidden_output,
                weights_hidden_output_gradients,
                "Hidden-to-output weights",
            ),
            (
                network.bias_output,
                bias_output_gradients,
                "Output biases",
            ),
        )

        updated_parameters = []

        for parameter, gradient, name in parameters_and_gradients:
            gradient = np.asarray(gradient, dtype=float)

            if gradient.shape != parameter.shape:
                raise ValueError(
                    f"{name} gradients must have shape {parameter.shape}, "
                    f"received {gradient.shape}."
                )

            if not np.all(np.isfinite(gradient)):
                raise ValueError(
                    f"{name} gradients must contain only finite values."
                )

            updated_parameter = (
                parameter - self.learning_rate * gradient
            )

            if not np.all(np.isfinite(updated_parameter)):
                raise ValueError(
                    f"{name} update produced non-finite values."
                )

            updated_parameters.append(updated_parameter)

        network.weights_input_hidden[...] = updated_parameters[0]
        network.bias_hidden[...] = updated_parameters[1]
        network.weights_hidden_output[...] = updated_parameters[2]
        network.bias_output[...] = updated_parameters[3]
