
import numpy as np
import pytest

from arena.experiments.supervised_experiment import (
    run_supervised_experiment,
)


def test_experiment_returns_finite_results() -> None:
    result = run_supervised_experiment(epochs=20)

    assert np.isfinite(result.initial_training_loss)
    assert np.isfinite(result.initial_evaluation_loss)
    assert np.isfinite(result.final_training_loss)
    assert np.isfinite(result.final_evaluation_loss)

    assert len(result.loss_history) == 20
    assert all(np.isfinite(loss) for loss in result.loss_history)
    assert len(result.evaluation_loss_history) == 20

    assert all(
        np.isfinite(loss)
        for loss in result.evaluation_loss_history
    )


def test_experiment_reduces_training_and_evaluation_loss() -> None:
    result = run_supervised_experiment(seed=42)

    assert result.final_training_loss < result.initial_training_loss
    assert result.final_evaluation_loss < result.initial_evaluation_loss


def test_final_training_loss_matches_last_epoch_loss() -> None:
    result = run_supervised_experiment(epochs=20)

    assert result.final_training_loss == pytest.approx(
        result.loss_history[-1]
    )


def test_experiment_is_reproducible_with_same_seed() -> None:
    first = run_supervised_experiment(seed=42, epochs=20)
    second = run_supervised_experiment(seed=42, epochs=20)

    assert first == second


def test_final_evaluation_loss_matches_last_epoch_loss() -> None:
    result = run_supervised_experiment(epochs=20)

    assert result.final_evaluation_loss == pytest.approx(
        result.evaluation_loss_history[-1]
    )


@pytest.mark.parametrize("epochs", [0, -1, 1.5, True])
def test_experiment_rejects_invalid_epochs(epochs: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        run_supervised_experiment(epochs=epochs)
