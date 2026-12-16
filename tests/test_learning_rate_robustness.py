
import numpy as np
import pytest

from arena.experiments.learning_rate_robustness import (
    run_learning_rate_robustness,
)


def run_small_experiment():
    """Run a small multi-seed experiment for testing."""

    return run_learning_rate_robustness(
        learning_rates=(0.01, 0.1),
        seeds=(42, 123),
        training_size=20,
        evaluation_size=10,
        epochs=5,
    )


def test_robustness_stores_results_for_each_seed() -> None:
    result = run_small_experiment()

    assert list(result.experiments_by_seed.keys()) == [42, 123]

    for comparison in result.experiments_by_seed.values():
        assert list(comparison.experiments.keys()) == [0.01, 0.1]

        for experiment in comparison.experiments.values():
            assert len(experiment.loss_history) == 5
            assert len(experiment.evaluation_loss_history) == 5


def test_robustness_calculates_summary_statistics() -> None:
    result = run_small_experiment()

    for rate, statistics in result.summary_by_learning_rate.items():
        experiments = [
            comparison.experiments[rate]
            for comparison in result.experiments_by_seed.values()
        ]

        training_losses = [
            experiment.final_training_loss
            for experiment in experiments
        ]

        evaluation_losses = [
            experiment.final_evaluation_loss
            for experiment in experiments
        ]

        assert statistics.mean_final_training_loss == pytest.approx(
            np.mean(training_losses)
        )

        assert statistics.std_final_training_loss == pytest.approx(
            np.std(training_losses, ddof=1)
        )

        assert statistics.mean_final_evaluation_loss == pytest.approx(
            np.mean(evaluation_losses)
        )

        assert statistics.std_final_evaluation_loss == pytest.approx(
            np.std(evaluation_losses, ddof=1)
        )


def test_each_seed_uses_same_initial_conditions_for_all_rates() -> None:
    result = run_small_experiment()

    for comparison in result.experiments_by_seed.values():
        experiments = list(comparison.experiments.values())

        initial_training_losses = [
            experiment.initial_training_loss
            for experiment in experiments
        ]

        initial_evaluation_losses = [
            experiment.initial_evaluation_loss
            for experiment in experiments
        ]

        assert len(set(initial_training_losses)) == 1
        assert len(set(initial_evaluation_losses)) == 1


def test_robustness_experiment_is_reproducible() -> None:
    first = run_small_experiment()
    second = run_small_experiment()

    assert first == second


@pytest.mark.parametrize(
    "seeds",
    [
        (),
        (42,),
        (42, 42),
        (-1, 123),
        (42, 1.5),
        (True, 123),
    ],
)
def test_robustness_rejects_invalid_seeds(
    seeds: tuple,
) -> None:
    with pytest.raises(ValueError):
        run_learning_rate_robustness(seeds=seeds)
