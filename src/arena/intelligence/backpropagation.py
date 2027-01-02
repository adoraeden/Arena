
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


def calculate_dqn_gradients(
    q_values: np.ndarray,
    target: float,
    action_index: int,
    hidden_values: np.ndarray,
    inputs: np.ndarray,
    weights_hidden_output: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate gradients for a DQN with a linear output layer."""

    q_values = np.asarray(q_values, dtype=float)
    hidden_values = np.asarray(hidden_values, dtype=float)
    inputs = np.asarray(inputs, dtype=float)
    weights_hidden_output = np.asarray(
        weights_hidden_output,
        dtype=float,
    )

    if q_values.ndim != 1 or q_values.size == 0:
        raise ValueError("q_values must be a non-empty 1D array")

    if hidden_values.ndim != 1 or hidden_values.size == 0:
        raise ValueError("hidden_values must be a non-empty 1D array")

    if inputs.ndim != 1 or inputs.size == 0:
        raise ValueError("inputs must be a non-empty 1D array")

    if weights_hidden_output.shape != (
        q_values.size,
        hidden_values.size,
    ):
        raise ValueError("Invalid output weight shape")

    if (
        isinstance(action_index, bool)
        or not isinstance(action_index, int)
        or not 0 <= action_index < q_values.size
    ):
        raise ValueError("Invalid action index")

    if (
        isinstance(target, bool)
        or not isinstance(target, (int, float))
        or not np.isfinite(target)
    ):
        raise ValueError("target must be a finite number")

    if not all(
        np.all(np.isfinite(values))
        for values in (
            q_values,
            hidden_values,
            inputs,
            weights_hidden_output,
        )
    ):
        raise ValueError("All arrays must contain finite values")

    # Linear output: derivative of activation is 1.
    output_deltas = np.zeros_like(q_values)
    output_deltas[action_index] = (
        2.0 * (q_values[action_index] - target)
    )

    weights_hidden_output_gradients = np.outer(
        output_deltas,
        hidden_values,
    )
    bias_output_gradients = output_deltas.copy()

    # Propagate error backwards through the tanh hidden layer.
    hidden_error_signals = (
        weights_hidden_output.T @ output_deltas
    )
    hidden_deltas = (
        hidden_error_signals * (1.0 - hidden_values**2)
    )

    weights_input_hidden_gradients = np.outer(
        hidden_deltas,
        inputs,
    )
    bias_hidden_gradients = hidden_deltas.copy()

    return (
        weights_input_hidden_gradients,
        bias_hidden_gradients,
        weights_hidden_output_gradients,
        bias_output_gradients,
    )