
from dataclasses import dataclass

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


def run_supervised_experiment(
    training_size: int = 100,
    evaluation_size: int = 25,
    epochs: int = 100,
    learning_rate: float = 0.1,
    seed: int | None = 42,
) -> SupervisedExperimentResult:
    """Run a reproducible supervised learning experiment."""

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

    loss_history = train(
        network,
        dataset.training_inputs,
        dataset.training_targets,
        optimizer,
        epochs=epochs,
    )

    final_training_loss = evaluate(
        network,
        dataset.training_inputs,
        dataset.training_targets,
    )

    final_evaluation_loss = evaluate(
        network,
        dataset.evaluation_inputs,
        dataset.evaluation_targets,
    )

    return SupervisedExperimentResult(
        initial_training_loss=initial_training_loss,
        initial_evaluation_loss=initial_evaluation_loss,
        final_training_loss=final_training_loss,
        final_evaluation_loss=final_evaluation_loss,
        loss_history=loss_history,
    )
