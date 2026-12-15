from dataclasses import dataclass

import numpy as np

from arena.experiments.supervised_dataset import (
    generate_supervised_dataset,
)
from arena.intelligence.network import FeedForwardNetwork
from arena.intelligence.optimizer import GradientDescent
from arena.intelligence.training import evaluate, train


@dataclass(frozen=True)
class SupervisedExperimentResult:
    """Store the results of a supervised learning experiment."""

    initial_training_loss: float
    initial_evaluation_loss: float
    final_training_loss: float
    final_evaluation_loss: float
    loss_history: list[float]
    evaluation_loss_history: list[float]


def run_supervised_experiment(
    training_size: int = 100,
    evaluation_size: int = 25,
    epochs: int = 100,
    learning_rate: float = 0.1,
    seed: int | None = 42,
) -> SupervisedExperimentResult:
    """Run a reproducible supervised learning experiment."""
    if (
        isinstance(epochs, bool)
        or not isinstance(epochs, (int, np.integer))
        or epochs <= 0
    ):
        raise ValueError("Epochs must be a positive integer.")
    dataset = generate_supervised_dataset(
        training_size=training_size,
        evaluation_size=evaluation_size,
        seed=seed,
    )

    network = FeedForwardNetwork(
        input_size=2,
        hidden_size=16,
        output_size=1,
        seed=seed,
    )

    optimizer = GradientDescent(
        learning_rate=learning_rate,
    )

    initial_training_loss = evaluate(
        network,
        dataset.training_inputs,
        dataset.training_targets,
    )

    initial_evaluation_loss = evaluate(
        network,
        dataset.evaluation_inputs,
        dataset.evaluation_targets,
    )

    loss_history = []
    evaluation_loss_history = []

    for _ in range(epochs):
        epoch_losses = train(
            network,
            dataset.training_inputs,
            dataset.training_targets,
            optimizer,
            epochs=1,
        )

        loss_history.append(epoch_losses[-1])

        evaluation_loss = evaluate(
            network,
            dataset.evaluation_inputs,
            dataset.evaluation_targets,
        )

        evaluation_loss_history.append(evaluation_loss)

    final_training_loss = loss_history[-1]
    final_evaluation_loss = evaluation_loss_history[-1]

    return SupervisedExperimentResult(
        initial_training_loss=initial_training_loss,
        initial_evaluation_loss=initial_evaluation_loss,
        final_training_loss=final_training_loss,
        final_evaluation_loss=final_evaluation_loss,
        evaluation_loss_history=evaluation_loss_history,
        loss_history=loss_history,
    )
