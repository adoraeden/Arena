
import numpy as np


def _prepare_loss_inputs(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert and validate prediction and target arrays."""
    predictions = np.asarray(predictions, dtype=float)
    targets = np.asarray(targets, dtype=float)

    if predictions.shape != targets.shape:
        raise ValueError(
            "Predictions and targets must have the same shape."
        )

    if predictions.size == 0:
        raise ValueError("Predictions and targets cannot be empty.")

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Predictions must contain only finite values.")

    if not np.all(np.isfinite(targets)):
        raise ValueError("Targets must contain only finite values.")

    return predictions, targets


def mean_squared_error(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Calculate the mean squared error between predictions and targets."""
    predictions, targets = _prepare_loss_inputs(predictions, targets)

    squared_errors = (predictions - targets) ** 2

    return float(np.mean(squared_errors))


def mean_squared_error_gradient(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    """Calculate the MSE gradient with respect to each prediction."""
    predictions, targets = _prepare_loss_inputs(predictions, targets)

    return 2.0 * (predictions - targets) / predictions.size
