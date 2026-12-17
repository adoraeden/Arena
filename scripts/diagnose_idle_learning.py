
from pathlib import Path

import numpy as np

from arena.intelligence.network import FeedForwardNetwork
from arena.intelligence.optimizer import GradientDescent
from arena.intelligence.training import train

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "results"
    / "imitation_dataset"
    / "imitation_dataset_seed_42.npz"
)

NETWORK_SEED = 123
SHUFFLE_SEED = 456

INPUT_SIZE = 11
HIDDEN_SIZE = 16
OUTPUT_SIZE = 4

LEARNING_RATE = 0.05
EPOCHS = 10

IDLE_INDEX = 3


def get_outputs(network, inputs):
    """Calculate network outputs for a batch of observations."""
    hidden = np.tanh(
        inputs @ network.weights_input_hidden.T
        + network.bias_hidden
    )

    return np.tanh(
        hidden @ network.weights_hidden_output.T
        + network.bias_output
    )


def inspect_idle_outputs(network, inputs, targets, stage):
    """Inspect the IDLE output for each actual action class."""
    outputs = get_outputs(network, inputs)
    actual_actions = np.argmax(targets, axis=1)

    print(f"\n{stage}")
    print("-" * 65)

    for action_index, action_name in enumerate(
        ["SEEK_RESOURCE", "AVOID_AGENT", "AVOID_BOUNDARY", "IDLE"]
    ):
        mask = actual_actions == action_index
        action_outputs = outputs[mask, IDLE_INDEX]

        print(
            f"{action_name:18} "
            f"IDLE score mean: {action_outputs.mean(): .5f} | "
            f"min: {action_outputs.min(): .5f} | "
            f"max: {action_outputs.max(): .5f} | "
            f"mean gradient: {np.mean(1.0 - action_outputs**2):.6f}"
        )

    idle_mask = actual_actions == IDLE_INDEX
    idle_outputs = outputs[idle_mask]

    idle_predictions = np.argmax(idle_outputs, axis=1)

    print(
        "\nCorrect IDLE predictions: "
        f"{np.sum(idle_predictions == IDLE_INDEX)}"
        f" / {len(idle_predictions)}"
    )


def main():
    with np.load(DATASET_PATH, allow_pickle=False) as data:
        training_inputs = data["training_inputs"].copy()
        training_targets = data["training_targets"].copy()
        evaluation_inputs = data["evaluation_inputs"].copy()
        evaluation_targets = data["evaluation_targets"].copy()

    rng = np.random.default_rng(SHUFFLE_SEED)
    permutation = rng.permutation(len(training_inputs))

    training_inputs = training_inputs[permutation]
    training_targets = training_targets[permutation]

    network = FeedForwardNetwork(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        output_size=OUTPUT_SIZE,
        seed=NETWORK_SEED,
    )

    optimizer = GradientDescent(
        learning_rate=LEARNING_RATE,
    )

    inspect_idle_outputs(
        network,
        evaluation_inputs,
        evaluation_targets,
        "BEFORE TRAINING",
    )

    for epoch in range(EPOCHS):
        train(
            network=network,
            inputs=training_inputs,
            targets=training_targets,
            optimizer=optimizer,
            epochs=1,
        )

        inspect_idle_outputs(
            network,
            evaluation_inputs,
            evaluation_targets,
            f"AFTER EPOCH {epoch + 1}",
        )


if __name__ == "__main__":
    main()
