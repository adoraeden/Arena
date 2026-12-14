
import numpy as np
import pytest

from arena.intelligence.backpropagation import (
    calculate_hidden_layer_gradients,
)


def _calculate_output_deltas(
    output_gradients: np.ndarray,
    output_values: np.ndarray,
) -> np.ndarray:
    """Account for the output layer's tanh activation."""
    return output_gradients * (1.0 - output_values**2)


def test_hidden_layer_gradients_calculate_expected_values() -> None:
    output_gradients = np.array([-0.1, 0.1])
    output_values = np.array([0.8, 0.2])

    weights_hidden_output = np.array([
        [0.2, -0.3, 0.4],
        [-0.5, 0.6, 0.1],
    ])

    hidden_values = np.array([0.5, -0.2, 0.7])
    inputs = np.array([0.5, -0.2])

    weight_gradients, bias_gradients = (
        calculate_hidden_layer_gradients(
            output_gradients,
            output_values,
            weights_hidden_output,
            hidden_values,
            inputs,
        )
    )

    expected_bias_gradients = np.array([
        -0.0414,
        0.065664,
        -0.002448,
    ])

    expected_weight_gradients = np.array([
        [-0.0207, 0.00828],
        [0.032832, -0.0131328],
        [-0.001224, 0.0004896],
    ])

    assert np.allclose(weight_gradients, expected_weight_gradients)
    assert np.allclose(bias_gradients, expected_bias_gradients)


def test_hidden_layer_gradients_have_correct_arena_shapes() -> None:
    output_gradients = np.zeros(4)
    output_values = np.zeros(4)
    weights_hidden_output = np.zeros((4, 16))
    hidden_values = np.zeros(16)
    inputs = np.zeros(11)

    weight_gradients, bias_gradients = (
        calculate_hidden_layer_gradients(
            output_gradients,
            output_values,
            weights_hidden_output,
            hidden_values,
            inputs,
        )
    )

    assert weight_gradients.shape == (16, 11)
    assert bias_gradients.shape == (16,)


def test_hidden_layer_gradients_reject_mismatched_output_shapes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        calculate_hidden_layer_gradients(
            np.zeros(4),
            np.zeros(3),
            np.zeros((3, 16)),
            np.zeros(16),
            np.zeros(11),
        )


def test_hidden_layer_gradients_reject_incorrect_weight_shape() -> None:
    with pytest.raises(ValueError, match="Expected output weights"):
        calculate_hidden_layer_gradients(
            np.zeros(4),
            np.zeros(4),
            np.zeros((4, 15)),
            np.zeros(16),
            np.zeros(11),
        )


def test_hidden_layer_gradients_reject_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        calculate_hidden_layer_gradients(
            np.zeros((2, 2)),
            np.zeros(4),
            np.zeros((4, 16)),
            np.zeros(16),
            np.zeros(11),
        )


def test_hidden_layer_gradients_reject_empty_arrays() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_hidden_layer_gradients(
            np.zeros(4),
            np.zeros(4),
            np.zeros((4, 16)),
            np.zeros(16),
            np.array([]),
        )


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_hidden_layer_gradients_reject_non_finite_values(
    invalid_value: float,
) -> None:
    with pytest.raises(ValueError, match="finite values"):
        calculate_hidden_layer_gradients(
            np.array([invalid_value, 0.0]),
            np.zeros(2),
            np.zeros((2, 3)),
            np.zeros(3),
            np.zeros(2),
        )
