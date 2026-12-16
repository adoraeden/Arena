import matplotlib.pyplot as plt
import numpy as np

from arena.experiments.learning_rate_comparison import (
    LearningRateComparisonResult,
)


def plot_learning_rate_comparison(
    result: LearningRateComparisonResult,
) -> plt.Figure:
    """Plot training and evaluation loss for different learning rates."""

    if not result.experiments:
        raise ValueError("At least one experiment is required.")

    for experiment in result.experiments.values():
        if (
            len(experiment.loss_history)
            != len(experiment.evaluation_loss_history)
        ):
            raise ValueError(
                "Training and evaluation histories must have equal lengths."
            )

        if not experiment.loss_history:
            raise ValueError("Loss histories cannot be empty.")

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    for rate, experiment in result.experiments.items():
        epochs = np.arange(len(experiment.loss_history) + 1)

        training_losses = [
            experiment.initial_training_loss,
            *experiment.loss_history,
        ]

        evaluation_losses = [
            experiment.initial_evaluation_loss,
            *experiment.evaluation_loss_history,
        ]

        label = f"LR {rate:g}"

        axes[0].plot(
            epochs,
            training_losses,
            label=label,
        )

        axes[1].plot(
            epochs,
            evaluation_losses,
            label=label,
        )

    axes[0].set_title("Training Loss")
    axes[1].set_title("Evaluation Loss")

    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Mean Squared Error (MSE)")
        axis.legend()
        axis.grid(True)

    figure.suptitle("Learning Rate Comparison")
    figure.tight_layout()

    return figure