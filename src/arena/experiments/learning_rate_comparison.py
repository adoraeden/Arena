import math
from collections.abc import Sequence
from dataclasses import dataclass

from arena.experiments.supervised_experiment import (
    SupervisedExperimentResult,
    run_supervised_experiment,
)


@dataclass(frozen=True)
class LearningRateComparisonResult:
    """Store supervised experiment results for different learning rates."""

    experiments: dict[float, SupervisedExperimentResult]


def compare_learning_rates(
    learning_rates: Sequence[float] = (0.01, 0.05, 0.1, 0.2),
    training_size: int = 100,
    evaluation_size: int = 25,
    epochs: int = 100,
    seed: int = 42,
) -> LearningRateComparisonResult:
    """Compare supervised experiments using different learning rates."""

    if not learning_rates:
        raise ValueError("At least one learning rate is required.")

    rates = []

    for rate in learning_rates:
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise ValueError("Learning rates must be numeric.")

        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("Learning rates must be positive and finite.")

        rates.append(float(rate))

    if len(rates) != len(set(rates)):
        raise ValueError("Learning rates must be unique.")

    experiments = {}

    for rate in rates:
        result = run_supervised_experiment(
            training_size=training_size,
            evaluation_size=evaluation_size,
            epochs=epochs,
            learning_rate=rate,
            seed=seed,
        )

        experiments[rate] = result

    return LearningRateComparisonResult(experiments=experiments)