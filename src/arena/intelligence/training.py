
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


def train(
    network: FeedForwardNetwork,
    inputs: np.ndarray,
    targets: np.ndarray,
    optimizer: GradientDescent,
    epochs: int,
) -> list[float]:
    """Train a network over a dataset and return loss history."""
    inputs = np.asarray(inputs, dtype=float)
    targets = np.asarray(targets, dtype=float)

    if (
        isinstance(epochs, bool)
        or not isinstance(epochs, (int, np.integer))
        or epochs <= 0
    ):
        raise ValueError("Epochs must be a positive integer.")

    if inputs.ndim != 2:
        raise ValueError("Training inputs must be two-dimensional.")

    if targets.ndim != 2:
        raise ValueError("Training targets must be two-dimensional.")

    if inputs.shape[0] == 0:
        raise ValueError("Training data cannot be empty.")

    if inputs.shape[0] != targets.shape[0]:
        raise ValueError(
            "Inputs and targets must contain the same number of examples."
        )

    if inputs.shape[1] != network.input_size:
        raise ValueError(
            f"Expected {network.input_size} input features, "
            f"received {inputs.shape[1]}."
        )

    if targets.shape[1] != network.output_size:
        raise ValueError(
            f"Expected {network.output_size} target values, "
            f"received {targets.shape[1]}."
        )

    if not np.all(np.isfinite(inputs)):
        raise ValueError("Training inputs must contain finite values.")

    if not np.all(np.isfinite(targets)):
        raise ValueError("Training targets must contain finite values.")

    loss_history = []

    for _ in range(epochs):
        for sample_inputs, sample_targets in zip(
            inputs,
            targets,
            strict=True,
        ):
            train_step(
                network,
                sample_inputs,
                sample_targets,
                optimizer,
            )

        sample_losses = []

        for sample_inputs, sample_targets in zip(
            inputs,
            targets,
            strict=True,
        ):
            predictions = network.forward(sample_inputs)

            sample_loss = mean_squared_error(
                predictions,
                sample_targets,
            )

            sample_losses.append(sample_loss)

        epoch_loss = float(np.mean(sample_losses))
        loss_history.append(epoch_loss)

    return loss_history


def evaluate(
    network: FeedForwardNetwork,
    inputs: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Evaluate a network on a dataset and return its mean squared error."""
    inputs = np.asarray(inputs, dtype=float)
    targets = np.asarray(targets, dtype=float)

    if inputs.ndim != 2:
        raise ValueError("Evaluation inputs must be two-dimensional.")

    if targets.ndim != 2:
        raise ValueError("Evaluation targets must be two-dimensional.")

    if inputs.shape[0] == 0:
        raise ValueError("Evaluation data cannot be empty.")

    if inputs.shape[0] != targets.shape[0]:
        raise ValueError(
            "Inputs and targets must contain the same number of examples."
        )

    if inputs.shape[1] != network.input_size:
        raise ValueError(
            f"Expected {network.input_size} input features, "
            f"received {inputs.shape[1]}."
        )

    if targets.shape[1] != network.output_size:
        raise ValueError(
            f"Expected {network.output_size} target values, "
            f"received {targets.shape[1]}."
        )

    if not np.all(np.isfinite(inputs)):
        raise ValueError("Evaluation inputs must contain finite values.")

    if not np.all(np.isfinite(targets)):
        raise ValueError("Evaluation targets must contain finite values.")

    predictions = []

    for sample_inputs in inputs:
        sample_predictions = network.forward(sample_inputs)
        predictions.append(sample_predictions)

    predictions = np.array(predictions)

    return mean_squared_error(predictions, targets)
