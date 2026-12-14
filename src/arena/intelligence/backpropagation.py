
import numpy as np


def _calculate_output_deltas(
    output_gradients: np.ndarray,
    output_values: np.ndarray,
) -> np.ndarray:
    """Account for the output layer's tanh activation."""
    return output_gradients * (1.0 - output_values**2)


def calculate_output_layer_gradients(
    output_gradients: np.ndarray,
    output_values: np.ndarray,
    hidden_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate weight and bias gradients for the output layer."""
    output_gradients = np.asarray(output_gradients, dtype=float)
    output_values = np.asarray(output_values, dtype=float)
    hidden_values = np.asarray(hidden_values, dtype=float)

    if output_gradients.ndim != 1 or output_values.ndim != 1:
        raise ValueError("Output gradients and values must be one-dimensional.")

    if hidden_values.ndim != 1:
        raise ValueError("Hidden values must be one-dimensional.")

    if output_gradients.shape != output_values.shape:
        raise ValueError(
            "Output gradients and values must have the same shape."
        )

    if output_gradients.size == 0 or hidden_values.size == 0:
        raise ValueError("Gradient and hidden value arrays cannot be empty.")

    if not all(
        np.all(np.isfinite(values))
        for values in (output_gradients, output_values, hidden_values)
    ):
        raise ValueError("All inputs must contain only finite values.")

    output_deltas = _calculate_output_deltas(
        output_gradients,
        output_values,
    )

    weight_gradients = np.outer(output_deltas, hidden_values)
    bias_gradients = output_deltas.copy()

    return weight_gradients, bias_gradients


def calculate_hidden_layer_gradients(
    output_gradients: np.ndarray,
    output_values: np.ndarray,
    weights_hidden_output: np.ndarray,
    hidden_values: np.ndarray,
    inputs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate weight and bias gradients for the hidden layer."""
    output_gradients = np.asarray(output_gradients, dtype=float)
    output_values = np.asarray(output_values, dtype=float)
    weights_hidden_output = np.asarray(
        weights_hidden_output,
        dtype=float,
    )
    hidden_values = np.asarray(hidden_values, dtype=float)
    inputs = np.asarray(inputs, dtype=float)

    if any(
        values.ndim != 1
        for values in (
            output_gradients,
            output_values,
            hidden_values,
            inputs,
        )
    ):
        raise ValueError(
            "Gradient and activation arrays must be one-dimensional."
        )

    if weights_hidden_output.ndim != 2:
        raise ValueError("Output weights must be two-dimensional.")

    if output_gradients.shape != output_values.shape:
        raise ValueError(
            "Output gradients and values must have the same shape."
        )

    expected_weight_shape = (
        output_values.size,
        hidden_values.size,
    )

    if weights_hidden_output.shape != expected_weight_shape:
        raise ValueError(
            f"Expected output weights with shape {expected_weight_shape}, "
            f"received {weights_hidden_output.shape}."
        )

    if any(
        values.size == 0
        for values in (
            output_gradients,
            hidden_values,
            inputs,
        )
    ):
        raise ValueError("Gradient and activation arrays cannot be empty.")

    if not all(
        np.all(np.isfinite(values))
        for values in (
            output_gradients,
            output_values,
            weights_hidden_output,
            hidden_values,
            inputs,
        )
    ):
        raise ValueError("All inputs must contain only finite values.")

    output_deltas = _calculate_output_deltas(
        output_gradients,
        output_values,
    )

    hidden_error_signals = weights_hidden_output.T @ output_deltas

    hidden_deltas = hidden_error_signals * (1.0 - hidden_values**2)

    weight_gradients = np.outer(hidden_deltas, inputs)
    bias_gradients = hidden_deltas.copy()

    return weight_gradients, bias_gradients
