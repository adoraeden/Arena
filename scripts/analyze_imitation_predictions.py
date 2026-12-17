
import numpy as np

from arena.agents.decision import DecisionType
from arena.agents.perception import AgentPerception
from arena.intelligence.genome import NeuralNetworkGenome
from arena.intelligence.policy import NeuralNetworkPolicy

DATASET_PATH = "results/imitation_dataset/imitation_dataset_seed_42.npz"
CHECKPOINT_PATH = "checkpoints/imitation_policy_seed_42.npz"

ACTION_ORDER = list(DecisionType)


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    """Calculate accuracy, per-action recall and confusion matrix."""
    class_count = len(ACTION_ORDER)

    confusion = np.zeros((class_count, class_count), dtype=int)

    np.add.at(confusion, (actual, predicted), 1)

    recall = {}

    for index, action in enumerate(ACTION_ORDER):
        count = int(confusion[index].sum())

        recall[action.name] = (
            float(confusion[index, index] / count)
            if count else 0.0
        )

    return {
        "accuracy": float(np.mean(actual == predicted)),
        "recall": recall,
        "confusion": confusion,
    }


def main() -> None:
    """Compare raw network predictions with masked policy predictions."""

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        inputs = data["evaluation_inputs"]
        targets = data["evaluation_targets"]

    with np.load(CHECKPOINT_PATH, allow_pickle=False) as checkpoint:
        genome = NeuralNetworkGenome(
            input_size=int(checkpoint["input_size"]),
            hidden_size=int(checkpoint["hidden_size"]),
            output_size=int(checkpoint["output_size"]),
            parameters=checkpoint["parameters"],
        )

    network = genome.to_network()
    policy = NeuralNetworkPolicy(network)

    actual = np.argmax(targets, axis=1)

    raw_predictions = []
    masked_predictions = []

    print("Analysing evaluation examples...")

    for row in inputs:
        perception = AgentPerception(
            *[float(value) for value in row]
        )

        # Network's highest-scoring output without action masking.
        raw_output = network.forward(row)
        raw_predictions.append(int(np.argmax(raw_output)))

        # Actual prediction made by ARENA's neural policy.
        decision = policy.decide(perception)
        masked_predictions.append(ACTION_ORDER.index(decision.action))

    raw_predictions = np.asarray(raw_predictions)
    masked_predictions = np.asarray(masked_predictions)

    raw_metrics = calculate_metrics(actual, raw_predictions)
    masked_metrics = calculate_metrics(actual, masked_predictions)

    for name, metrics in (
        ("RAW NETWORK PREDICTIONS", raw_metrics),
        ("MASKED POLICY PREDICTIONS", masked_metrics),
    ):
        print(f"\n{name}")
        print("-" * 45)

        print(f"Accuracy: {metrics['accuracy']:.4f}")

        print("\nPer-action recall:")
        for action, recall in metrics["recall"].items():
            print(f"{action:20} {recall:.4f}")

        print("\nConfusion matrix:")
        print("Rows = actual, columns = predicted")
        for row in metrics["confusion"]:
            print(row)

    print("\nANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
