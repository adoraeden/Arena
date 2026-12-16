from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from arena.experiments.learning_rate_comparison import (
    LearningRateComparisonResult,
    compare_learning_rates,
)


@dataclass(frozen=True)
class LearningRateStatistics:
    """Store aggregate results for one learning rate."""

    mean_final_training_loss: float
    std_final_training_loss: float
    mean_final_evaluation_loss: float
    std_final_evaluation_loss: float


@dataclass(frozen=True)
class LearningRateRobustnessResult:
    """Store multi-seed experiments and their aggregate statistics."""

    experiments_by_seed: dict[int, LearningRateComparisonResult]
    summary_by_learning_rate: dict[float, LearningRateStatistics]

def run_learning_rate_robustness(
    learning_rates: Sequence[float] = (0.01, 0.05, 0.1, 0.2),
    seeds: Sequence[int] = (42, 123, 7, 99, 2026),
    training_size: int = 100,
    evaluation_size: int = 25,
    epochs: int = 100,
) -> LearningRateRobustnessResult:
    """Compare learning rates across multiple random seeds."""

    seed_values = tuple(seeds)
    rate_values = tuple(learning_rates)

    if len(seed_values) < 2:
        raise ValueError("At least two random seeds are required.")

    if not rate_values:
        raise ValueError("At least one learning rate is required.")

    normalized_seeds = []

    for seed in seed_values:
        if (
            isinstance(seed, bool)
            or not isinstance(seed, (int, np.integer))
            or seed < 0
        ):
            raise ValueError(
                "Seeds must be non-negative integers."
            )

        normalized_seeds.append(int(seed))

    if len(normalized_seeds) != len(set(normalized_seeds)):
        raise ValueError("Random seeds must be unique.")

    experiments_by_seed = {}

    for seed in normalized_seeds:
        comparison = compare_learning_rates(
            learning_rates=rate_values,
            training_size=training_size,
            evaluation_size=evaluation_size,
            epochs=epochs,
            seed=seed,
        )

        experiments_by_seed[seed] = comparison

    learning_rate_values = tuple(
        next(iter(experiments_by_seed.values())).experiments
    )

    summary_by_learning_rate = {}

    for rate in learning_rate_values:
        experiments = [
            experiments_by_seed[seed].experiments[rate]
            for seed in normalized_seeds
        ]

        training_losses = np.array(
            [
                experiment.final_training_loss
                for experiment in experiments
            ]
        )

        evaluation_losses = np.array(
            [
                experiment.final_evaluation_loss
                for experiment in experiments
            ]
        )

        summary_by_learning_rate[rate] = LearningRateStatistics(
            mean_final_training_loss=float(np.mean(training_losses)),
            std_final_training_loss=float(
                np.std(training_losses, ddof=1)
            ),
            mean_final_evaluation_loss=float(
                np.mean(evaluation_losses)
            ),
            std_final_evaluation_loss=float(
                np.std(evaluation_losses, ddof=1)
            ),
        )

    return LearningRateRobustnessResult(
        experiments_by_seed=experiments_by_seed,
        summary_by_learning_rate=summary_by_learning_rate,
    )