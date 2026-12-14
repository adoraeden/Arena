import numpy as np
import pytest

from arena.intelligence.backpropagation import (
    calculate_output_layer_gradients,
)


def test_output_layer_gradients_calculate_expected_values() -> None:
    output_gradients = np.array([-0.1, 0.1, -0.05, 0.2])
    output_values = np.array([0.8, 0.2, -0.1, 0.4])
    hidden_values = np.array([0.5, -0.2, 0.7])

    weight_gradients, bias_gradients = (
        calculate_output_layer_gradients(
            output_gradients,
            output_values,
            hidden_values,
        )
    )

    expected_bias_gradients = np.array([
        -0.036,
        0.096,
        -0.0495,
        0.168,
    ])

    expected_weight_gradients = np.array([
        [-0.018, 0.0072, -0.0252],
        [0.048, -0.0192, 0.0672],
        [-0.02475, 0.0099, -0.03465],
        [0.084, -0.0336, 0.1176],
    ])

    assert np.allclose(weight_gradients, expected_weight_gradients)
    assert np.allclose(bias_gradients, expected_bias_gradients)


def test_output_layer_gradients_have_correct_shapes() -> None:
    output_gradients = np.zeros(4)
    output_values = np.zeros(4)
    hidden_values = np.zeros(16)

    weight_gradients, bias_gradients = (
        calculate_output_layer_gradients(
            output_gradients,
            output_values,
            hidden_values,
        )
    )

    assert weight_gradients.shape == (4, 16)
    assert bias_gradients.shape == (4,)


def test_output_layer_gradients_reject_mismatched_output_shapes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        calculate_output_layer_gradients(
            np.zeros(4),
            np.zeros(3),
            np.zeros(16),
        )


def test_output_layer_gradients_reject_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        calculate_output_layer_gradients(
            np.zeros((2, 2)),
            np.zeros(4),
            np.zeros(16),
        )


def test_output_layer_gradients_reject_empty_arrays() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_output_layer_gradients(
            np.zeros(4),
            np.zeros(4),
            np.array([]),
        )


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_output_layer_gradients_reject_non_finite_values(
    invalid_value: float,
) -> None:
    with pytest.raises(ValueError, match="finite values"):
        calculate_output_layer_gradients(
            np.array([invalid_value, 0.0]),
            np.zeros(2),
            np.zeros(3),
        )