
import numpy as np
import pytest

from arena.intelligence.loss import mean_squared_error


def test_mean_squared_error_calculates_average_squared_difference() -> None:
    predictions = np.array([0.8, 0.2, -0.1, 0.4])
    targets = np.array([1.0, 0.0, 0.0, 0.0])

    loss = mean_squared_error(predictions, targets)

    assert loss == pytest.approx(0.0625)


def test_mean_squared_error_returns_zero_for_matching_values() -> None:
    values = np.array([0.2, 0.5, 0.8])

    loss = mean_squared_error(values, values)

    assert loss == 0.0


def test_mean_squared_error_supports_multidimensional_arrays() -> None:
    predictions = np.array([[1.0, 2.0], [3.0, 4.0]])
    targets = np.array([[1.0, 1.0], [2.0, 4.0]])

    loss = mean_squared_error(predictions, targets)

    assert loss == pytest.approx(0.5)


def test_mean_squared_error_rejects_different_shapes() -> None:
    predictions = np.array([1.0, 2.0])
    targets = np.array([[1.0, 2.0]])

    with pytest.raises(ValueError, match="same shape"):
        mean_squared_error(predictions, targets)


def test_mean_squared_error_rejects_empty_arrays() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        mean_squared_error(np.array([]), np.array([]))


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_mean_squared_error_rejects_non_finite_values(
    invalid_value: float,
) -> None:
    predictions = np.array([1.0, invalid_value])
    targets = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="finite values"):
        mean_squared_error(predictions, targets)
