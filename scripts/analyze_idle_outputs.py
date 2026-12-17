
import numpy as np

from arena.intelligence.genome import NeuralNetworkGenome

DATASET_PATH = "results/imitation_dataset/imitation_dataset_seed_42.npz"
CHECKPOINT_PATH = "checkpoints/imitation_policy_class_weighted_seed_42.npz"

ACTIONS = [
    "SEEK_RESOURCE",
    "AVOID_AGENT",
    "AVOID_BOUNDARY",
    "IDLE",
]


def main() -> None:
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

    actual = np.argmax(targets, axis=1)
    idle_inputs = inputs[actual == ACTIONS.index("IDLE")]

    outputs = np.array([
        network.forward(row) for row in idle_inputs
    ])

    predictions = np.argmax(outputs, axis=1)

    print(f"Evaluation IDLE examples: {len(idle_inputs)}")
    print("\nAverage network output for actual IDLE examples:")

    for index, action in enumerate(ACTIONS):
        print(f"{action:20} {outputs[:, index].mean():.4f}")

    print("\nWhich action received the highest score?")

    for index, action in enumerate(ACTIONS):
        print(
            f"{action:20} "
            f"{np.sum(predictions == index)} examples"
        )

    print("\nANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
