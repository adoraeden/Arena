
from pathlib import Path

import numpy as np

from arena.intelligence.network import FeedForwardNetwork

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "results"
    / "imitation_dataset"
    / "imitation_dataset_seed_42.npz"
)

network = FeedForwardNetwork(11, 16, 4, seed=123)

with np.load(DATASET_PATH, allow_pickle=False) as data:
    inputs = data["training_inputs"]
    targets = data["training_targets"]

hidden = np.tanh(
    inputs @ network.weights_input_hidden.T
    + network.bias_hidden
)

outputs = np.tanh(
    hidden @ network.weights_hidden_output.T
    + network.bias_output
)

# Gradient for the IDLE output, before any training.
idle_gradient = (
    2.0
    * (outputs[:, 3] - targets[:, 3])
    / targets.shape[1]
    * (1.0 - outputs[:, 3] ** 2)
)

names = [
    "SEEK_RESOURCE",
    "AVOID_AGENT",
    "AVOID_BOUNDARY",
    "IDLE",
]

print("INITIAL IDLE OUTPUT GRADIENTS")
print("-" * 55)

for index, name in enumerate(names):
    mask = np.argmax(targets, axis=1) == index
    gradients = idle_gradient[mask]

    print(
        f"{name:18} "
        f"count={len(gradients):6} "
        f"mean={gradients.mean(): .8f} "
        f"sum={gradients.sum(): .5f}"
    )

print("\nInterpretation:")
print("Positive gradient = pushes IDLE output downward.")
print("Negative gradient = pushes IDLE output upward.")
