

import json
from pathlib import Path

import numpy as np

from arena.agents.decision import DecisionType
from arena.agents.perception import AgentPerception
from arena.intelligence.genome import NeuralNetworkGenome
from arena.intelligence.network import FeedForwardNetwork
from arena.intelligence.optimizer import GradientDescent
from arena.intelligence.policy import NeuralNetworkPolicy
from arena.intelligence.training import evaluate, train

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "results"
    / "imitation_dataset"
    / "imitation_dataset_seed_42.npz"
)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results" / "imitation_training"

DATASET_SEED = 42
NETWORK_SEED = 123
SHUFFLE_SEED = 456

INPUT_SIZE = 11
HIDDEN_SIZE = 16
OUTPUT_SIZE = 4

LEARNING_RATE = 0.05
EPOCHS = 10


def predict_actions(
    network: FeedForwardNetwork,
    inputs: np.ndarray,
) -> np.ndarray:
    """Predict actions using the same availability rules as ARENA."""
    policy = NeuralNetworkPolicy(network)

    action_indices = {
        action: index
        for index, action in enumerate(DecisionType)
    }

    predictions = []

    for row in inputs:
        perception = AgentPerception(
            *[float(value) for value in row]
        )

        decision = policy.decide(perception)
        predictions.append(action_indices[decision.action])

    return np.asarray(predictions, dtype=int)


def calculate_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict:
    """Calculate accuracy, per-action recall and confusion matrix."""
    actual = np.argmax(targets, axis=1)
    action_count = len(DecisionType)

    confusion = np.zeros(
        (action_count, action_count),
        dtype=int,
    )

    np.add.at(confusion, (actual, predictions), 1)

    per_action_recall = {}

    for index, action in enumerate(DecisionType):
        actual_count = int(confusion[index].sum())

        per_action_recall[action.name] = (
            float(confusion[index, index] / actual_count)
            if actual_count
            else 0.0
        )

    return {
        "accuracy": float(np.mean(actual == predictions)),
        "majority_class_baseline": float(
            np.max(np.bincount(actual, minlength=action_count))
            / len(actual)
        ),
        "per_action_recall": per_action_recall,
        "confusion_matrix": confusion.tolist(),
    }


def print_metrics(name: str, metrics: dict) -> None:
    """Display classification metrics."""
    print(f"\n{name}")
    print("-" * 40)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(
        "Majority-class baseline: "
        f"{metrics['majority_class_baseline']:.4f}"
    )

    print("\nPer-action recall:")

    for action, recall in metrics["per_action_recall"].items():
        print(f"{action:20} {recall:.4f}")


def main() -> None:
    """Train and evaluate the ARENA imitation-learning network."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Saved imitation dataset not found: {DATASET_PATH}"
        )

    print("Loading saved imitation dataset...")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        training_inputs = data["training_inputs"].copy()
        training_targets = data["training_targets"].copy()
        evaluation_inputs = data["evaluation_inputs"].copy()
        evaluation_targets = data["evaluation_targets"].copy()

    print(f"Training examples: {len(training_inputs)}")
    print(f"Evaluation examples: {len(evaluation_inputs)}")

    # Reproducibly shuffle training observations and their matching targets.
    rng = np.random.default_rng(SHUFFLE_SEED)
    permutation = rng.permutation(len(training_inputs))

    training_inputs = training_inputs[permutation]
    training_targets = training_targets[permutation]

    # Create the actual ARENA agent-policy architecture.
    network = FeedForwardNetwork(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        output_size=OUTPUT_SIZE,
        seed=NETWORK_SEED,
    )

    optimizer = GradientDescent(
        learning_rate=LEARNING_RATE,
    )

    # Record initial evaluation performance.
    initial_eval_loss = evaluate(
        network,
        evaluation_inputs,
        evaluation_targets,
    )

    initial_predictions = predict_actions(
        network,
        evaluation_inputs,
    )

    initial_metrics = calculate_metrics(
        evaluation_targets,
        initial_predictions,
    )

    print(f"\nInitial evaluation MSE: {initial_eval_loss:.6f}")

    # Train one epoch at a time to display progress.
    loss_history = []

    print("\nStarting supervised imitation training...")

    for epoch in range(EPOCHS):
        epoch_losses = train(
            network=network,
            inputs=training_inputs,
            targets=training_targets,
            optimizer=optimizer,
            epochs=1,
        )

        epoch_loss = epoch_losses[0]
        loss_history.append(epoch_loss)

        print(
            f"Epoch {epoch + 1:02}/{EPOCHS} "
            f"| Training MSE: {epoch_loss:.6f}"
        )

    # Evaluate the trained network.
    training_loss = evaluate(
        network,
        training_inputs,
        training_targets,
    )

    evaluation_loss = evaluate(
        network,
        evaluation_inputs,
        evaluation_targets,
    )

    training_predictions = predict_actions(
        network,
        training_inputs,
    )

    evaluation_predictions = predict_actions(
        network,
        evaluation_inputs,
    )

    training_metrics = calculate_metrics(
        training_targets,
        training_predictions,
    )

    evaluation_metrics = calculate_metrics(
        evaluation_targets,
        evaluation_predictions,
    )

    print(f"\nInitial evaluation MSE: {initial_eval_loss:.6f}")
    print(f"Final training MSE:     {training_loss:.6f}")
    print(f"Final evaluation MSE:   {evaluation_loss:.6f}")

    print_metrics("TRAINING PERFORMANCE", training_metrics)
    print_metrics("EVALUATION PERFORMANCE", evaluation_metrics)

    # Save trained parameters in the existing genome representation.
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    genome = NeuralNetworkGenome.from_network(network)

    checkpoint_path = (
        CHECKPOINT_DIR / "imitation_policy_xavier_seed_42.npz"
    )

    np.savez_compressed(
        checkpoint_path,
        input_size=np.array(INPUT_SIZE),
        hidden_size=np.array(HIDDEN_SIZE),
        output_size=np.array(OUTPUT_SIZE),
        parameters=genome.parameters,
    )

    report = {
        "dataset_seed": DATASET_SEED,
        "network_seed": NETWORK_SEED,
        "shuffle_seed": SHUFFLE_SEED,
        "architecture": [INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE],
        "parameter_count": int(genome.parameters.size),
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "training_examples": int(len(training_inputs)),
        "evaluation_examples": int(len(evaluation_inputs)),
        "initial_evaluation_mse": initial_eval_loss,
        "final_training_mse": training_loss,
        "final_evaluation_mse": evaluation_loss,
        "loss_history": loss_history,
        "initial_evaluation_metrics": initial_metrics,
        "training_metrics": training_metrics,
        "evaluation_metrics": evaluation_metrics,
    }

    report_path = (
        RESULTS_DIR / "xavier_imitation_training_seed_42.json"
    )

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nTRAINING COMPLETE")
    print(f"Model checkpoint: {checkpoint_path}")
    print(f"Experiment report: {report_path}")


if __name__ == "__main__":
    main()
