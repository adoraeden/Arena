import numpy as np
import pytest

from arena.experiments.learning_rate_comparison import (
    compare_learning_rates,
)


def test_comparison_returns_results_for_each_learning_rate() -> None:
    result = compare_learning_rates(
        learning_rates=(0.01, 0.1),
        epochs=5,
    )

    assert list(result.experiments.keys()) == [0.01, 0.1]

    for experiment in result.experiments.values():
        assert len(experiment.loss_history) == 5
        assert len(experiment.evaluation_loss_history) == 5

        assert all(np.isfinite(loss) for loss in experiment.loss_history)
        assert all(
            np.isfinite(loss)
            for loss in experiment.evaluation_loss_history
        )


def test_comparison_uses_same_initial_conditions() -> None:
    result = compare_learning_rates(
        learning_rates=(0.01, 0.1),
        epochs=5,
        seed=42,
    )

    slower = result.experiments[0.01]
    faster = result.experiments[0.1]

    assert slower.initial_training_loss == pytest.approx(
        faster.initial_training_loss
    )
    assert slower.initial_evaluation_loss == pytest.approx(
        faster.initial_evaluation_loss
    )


def test_comparison_is_reproducible() -> None:
    first = compare_learning_rates(
        learning_rates=(0.01, 0.1),
        epochs=5,
        seed=42,
    )

    second = compare_learning_rates(
        learning_rates=(0.01, 0.1),
        epochs=5,
        seed=42,
    )

    assert first == second


@pytest.mark.parametrize(
    "learning_rates",
    [
        [],
        (0.1, 0.1),
        (0.0,),
        (-0.1,),
        (float("inf"),),
        (float("nan"),),
        (True,),
        ("0.1",),
    ],
)
def test_comparison_rejects_invalid_learning_rates(
    learning_rates: tuple | list,
) -> None:
    with pytest.raises(ValueError):
        compare_learning_rates(learning_rates=learning_rates)