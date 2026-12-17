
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

BASELINE_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "imitation_policy_seed_42.npz"
)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results" / "imitation_training"

NETWORK_SEED = 123
SHUFFLE_SEED = 456

INPUT_SIZE = 11
HIDDEN_SIZE = 16
OUTPUT_SIZE = 4

LEARNING_RATE = 0.05
EPOCHS = 10

ACTION_ORDER = list(DecisionType)


def load_network(checkpoint_path: Path) -> FeedForwardNetwork:
    """Load a saved network checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
        genome = NeuralNetworkGenome(
            input_size=int(checkpoint["input_size"]),
            hidden_size=int(checkpoint["hidden_size"]),
            output_size=int(checkpoint["output_size"]),
            parameters=checkpoint["parameters"],
        )

    return genome.to_network()


def collect_predictions(
    network: FeedForwardNetwork,
    inputs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect raw and action-masked predictions."""
    policy = NeuralNetworkPolicy(network)

    raw_predictions = []
    masked_predictions = []

    for row in inputs:
        raw_output = network.forward(row)
        raw_predictions.append(int(np.argmax(raw_output)))

        perception = AgentPerception(
            *[float(value) for value in row]
        )

        decision = policy.decide(perception)
        masked_predictions.append(ACTION_ORDER.index(decision.action))

    return (
        np.asarray(raw_predictions, dtype=int),
        np.asarray(masked_predictions, dtype=int),
    )


def calculate_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict:
    """Calculate accuracy, per-action recall and confusion matrix."""
    actual = np.argmax(targets, axis=1)
    action_count = len(ACTION_ORDER)

    confusion = np.zeros(
        (action_count, action_count),
        dtype=int,
    )

    np.add.at(confusion, (actual, predictions), 1)

    recall = {}

    for index, action in enumerate(ACTION_ORDER):
        actual_count = int(confusion[index].sum())

        recall[action.name] = (
            float(confusion[index, index] / actual_count)
            if actual_count
            else 0.0
        )

    return {
        "accuracy": float(np.mean(actual == predictions)),
        "per_action_recall": recall,
        "confusion_matrix": confusion.tolist(),
    }


def print_metrics(name: str, metrics: dict) -> None:
    """Display classification results."""
    print(f"\n{name}")
    print("-" * 45)
    print(f"Accuracy: {metrics['accuracy']:.4f}")

    for action, recall in metrics["per_action_recall"].items():
        print(f"{action:20} {recall:.4f}")


def main() -> None:
    """Train and compare a class-weighted imitation network."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    print("Loading imitation dataset...")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        training_inputs = data["training_inputs"].copy()
        training_targets = data["training_targets"].copy()
        evaluation_inputs = data["evaluation_inputs"].copy()
        evaluation_targets = data["evaluation_targets"].copy()

    print(f"Training examples: {len(training_inputs)}")
    print(f"Evaluation examples: {len(evaluation_inputs)}")

    # Load the original model for a direct comparison.
    baseline_network = load_network(BASELINE_CHECKPOINT_PATH)

    baseline_raw, baseline_masked = collect_predictions(
        baseline_network,
        evaluation_inputs,
    )

    baseline_raw_metrics = calculate_metrics(
        evaluation_targets,
        baseline_raw,
    )

    baseline_masked_metrics = calculate_metrics(
        evaluation_targets,
        baseline_masked,
    )

    # Reproduce the original experiment's training shuffle.
    rng = np.random.default_rng(SHUFFLE_SEED)
    permutation = rng.permutation(len(training_inputs))

    training_inputs = training_inputs[permutation]
    training_targets = training_targets[permutation]

    # Convert bipolar targets into action class indices.
    training_labels = np.argmax(training_targets, axis=1)

    class_counts = np.bincount(
        training_labels,
        minlength=OUTPUT_SIZE,
    )

    if np.any(class_counts == 0):
        raise ValueError("Every action must have training examples.")

    # Balanced inverse-frequency weights.
    class_weights = len(training_labels) / (
    len(ACTION_ORDER) * class_counts
)

  # Give IDLE three times its original class weight.
    idle_index = ACTION_ORDER.index(DecisionType.IDLE)
    class_weights[idle_index] *= 3.0

# Keep the average sample weight at 1.
    class_weights /= np.average(
    class_weights,
    weights=class_counts,
)

    sample_weights = class_weights[training_labels]

    print("\nCLASS DISTRIBUTION AND WEIGHTS")
    print("-" * 45)

    for index, action in enumerate(ACTION_ORDER):
        print(
            f"{action.name:20} "
            f"count={class_counts[index]:6} "
            f"weight={class_weights[index]:.4f}"
        )

    print(f"Average sample weight: {sample_weights.mean():.4f}")

    # Use the same architecture and initial seed as the baseline.
    network = FeedForwardNetwork(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        output_size=OUTPUT_SIZE,
        seed=NETWORK_SEED,
    )

    initial_eval_loss = evaluate(
        network,
        evaluation_inputs,
        evaluation_targets,
    )

    optimizer = GradientDescent(
        learning_rate=LEARNING_RATE,
    )

    print("\nStarting class-weighted training...")

    loss_history = train(
        network=network,
        inputs=training_inputs,
        targets=training_targets,
        optimizer=optimizer,
        epochs=EPOCHS,
        sample_weights=sample_weights,
    )

    # Evaluate using ordinary, unweighted MSE.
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

    weighted_raw, weighted_masked = collect_predictions(
        network,
        evaluation_inputs,
    )

    weighted_raw_metrics = calculate_metrics(
        evaluation_targets,
        weighted_raw,
    )

    weighted_masked_metrics = calculate_metrics(
        evaluation_targets,
        weighted_masked,
    )

    print(f"\nInitial evaluation MSE: {initial_eval_loss:.6f}")
    print(f"Final training MSE:     {training_loss:.6f}")
    print(f"Final evaluation MSE:   {evaluation_loss:.6f}")

    print_metrics(
        "BASELINE RAW PREDICTIONS",
        baseline_raw_metrics,
    )

    print_metrics(
        "CLASS-WEIGHTED RAW PREDICTIONS",
        weighted_raw_metrics,
    )

    print_metrics(
        "BASELINE MASKED POLICY",
        baseline_masked_metrics,
    )

    print_metrics(
        "CLASS-WEIGHTED MASKED POLICY",
        weighted_masked_metrics,
    )

    # Save the new model separately.
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    genome = NeuralNetworkGenome.from_network(network)

    checkpoint_path = (
        CHECKPOINT_DIR
        / "imitation_policy_idle_weighted_seed_42.npz"
    )

    np.savez_compressed(
        checkpoint_path,
        input_size=np.array(INPUT_SIZE),
        hidden_size=np.array(HIDDEN_SIZE),
        output_size=np.array(OUTPUT_SIZE),
        parameters=genome.parameters,
    )

    report = {
        "experiment": "class_weighted_imitation_learning",
        "architecture": [INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE],
        "network_seed": NETWORK_SEED,
        "shuffle_seed": SHUFFLE_SEED,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "class_counts": {
            action.name: int(class_counts[index])
            for index, action in enumerate(ACTION_ORDER)
        },
        "class_weights": {
            action.name: float(class_weights[index])
            for index, action in enumerate(ACTION_ORDER)
        },
        "initial_evaluation_mse": initial_eval_loss,
        "final_training_mse": training_loss,
        "final_evaluation_mse": evaluation_loss,
        "loss_history": loss_history,
        "baseline_raw_metrics": baseline_raw_metrics,
        "class_weighted_raw_metrics": weighted_raw_metrics,
        "baseline_masked_metrics": baseline_masked_metrics,
        "class_weighted_masked_metrics": weighted_masked_metrics,
    }

    report_path = (
      RESULTS_DIR
    / "idle_weighted_imitation_seed_42.json"
)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nCLASS-WEIGHTED EXPERIMENT COMPLETE")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
