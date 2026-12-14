
import numpy as np

from arena.intelligence.backpropagation import (
    calculate_hidden_layer_gradients,
    calculate_output_layer_gradients,
)
from arena.intelligence.loss import (
    mean_squared_error,
    mean_squared_error_gradient,
)
from arena.intelligence.network import FeedForwardNetwork
from arena.intelligence.optimizer import GradientDescent


def train_step(
    network: FeedForwardNetwork,
    inputs: np.ndarray,
    targets: np.ndarray,
    optimizer: GradientDescent,
) -> float:
    """Perform one complete supervised training step."""
    predictions, hidden_values = network.forward_with_cache(inputs)

    loss = mean_squared_error(predictions, targets)

    output_gradients = mean_squared_error_gradient(
        predictions,
        targets,
    )

    weights_hidden_output_gradients, bias_output_gradients = (
        calculate_output_layer_gradients(
            output_gradients,
            predictions,
            hidden_values,
        )
    )

    weights_input_hidden_gradients, bias_hidden_gradients = (
        calculate_hidden_layer_gradients(
            output_gradients,
            predictions,
            network.weights_hidden_output,
            hidden_values,
            inputs,
        )
    )

    optimizer.step(
        network,
        weights_input_hidden_gradients,
        bias_hidden_gradients,
        weights_hidden_output_gradients,
        bias_output_gradients,
    )

    return loss
