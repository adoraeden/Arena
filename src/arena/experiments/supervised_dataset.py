
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SupervisedDataset:
    """Store separate training and evaluation datasets."""

    training_inputs: np.ndarray
    training_targets: np.ndarray
    evaluation_inputs: np.ndarray
    evaluation_targets: np.ndarray

def _calculate_targets(inputs: np.ndarray) -> np.ndarray:
    """Calculate target outputs using the experiment's known relationship."""
    first_feature = inputs[:, 0:1]
    second_feature = inputs[:, 1:2]

    hidden_values = np.tanh(
        0.8 * first_feature - 0.4 * second_feature
    )

    targets = np.tanh(hidden_values + 0.2)

    return targets


def generate_supervised_dataset(
    training_size: int = 100,
    evaluation_size: int = 25,
    seed: int | None = 42,
) -> SupervisedDataset:
    """Generate reproducible training and evaluation datasets."""

    if (
        isinstance(training_size, bool)
        or not isinstance(training_size, (int, np.integer))
        or training_size <= 0
    ):
        raise ValueError("Training size must be a positive integer.")

    if (
        isinstance(evaluation_size, bool)
        or not isinstance(evaluation_size, (int, np.integer))
        or evaluation_size <= 0
    ):
        raise ValueError("Evaluation size must be a positive integer.")

    rng = np.random.default_rng(seed)

    training_inputs = rng.uniform(
        -1.0, 1.0, size=(training_size, 2)
    )

    evaluation_inputs = rng.uniform(
        -1.0, 1.0, size=(evaluation_size, 2)
    )

    training_targets = _calculate_targets(training_inputs)
    evaluation_targets = _calculate_targets(evaluation_inputs)

    return SupervisedDataset(
        training_inputs=training_inputs,
        training_targets=training_targets,
        evaluation_inputs=evaluation_inputs,
        evaluation_targets=evaluation_targets,
    )

