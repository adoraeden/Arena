import matplotlib.pyplot as plt
import numpy as np

from arena.experiments.supervised_experiment import (
    SupervisedExperimentResult,
)


def plot_learning_curves(
    result: SupervisedExperimentResult,
) -> plt.Figure:
    """Plot training and evaluation loss across epochs."""

    if len(result.loss_history) != len(result.evaluation_loss_history):
        raise ValueError("Training and evaluation histories must have equal lengths.")

    if not result.loss_history:
        raise ValueError("Loss histories cannot be empty.")

    epochs = np.arange(len(result.loss_history) + 1)

    training_losses = [
        result.initial_training_loss,
        *result.loss_history,
    ]

    evaluation_losses = [
        result.initial_evaluation_loss,
        *result.evaluation_loss_history,
    ]

    figure, axis = plt.subplots()

    axis.plot(
        epochs,
        training_losses,
        label="Training loss",
    )

    axis.plot(
        epochs,
        evaluation_losses,
        label="Evaluation loss",
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Mean Squared Error (MSE)")
    axis.set_title("Training and Evaluation Loss")

    axis.legend()
    axis.grid(True)

    return figure
