import numpy as np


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

    output_deltas = output_gradients * (1.0 - output_values**2)

    weight_gradients = np.outer(output_deltas, hidden_values)
    bias_gradients = output_deltas.copy()

    return weight_gradients, bias_gradients