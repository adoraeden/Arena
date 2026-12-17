
import numpy as np

DATASET_PATH = "results/imitation_dataset/imitation_dataset_seed_42.npz"

ACTIONS = [
    "SEEK_RESOURCE",
    "AVOID_AGENT",
    "AVOID_BOUNDARY",
    "IDLE",
]

FEATURES = [
    "energy_ratio",
    "resource_distance",
    "resource_direction_x",
    "resource_direction_y",
    "agent_distance",
    "agent_direction_x",
    "agent_direction_y",
    "left_boundary_distance",
    "right_boundary_distance",
    "top_boundary_distance",
    "bottom_boundary_distance",
]


def main() -> None:
    with np.load(DATASET_PATH, allow_pickle=False) as data:
        inputs = data["training_inputs"]
        targets = data["training_targets"]

    labels = np.argmax(targets, axis=1)

    print("FEATURE DISTRIBUTIONS BY ACTION")
    print("=" * 75)

    for action_index, action in enumerate(ACTIONS):
        rows = inputs[labels == action_index]

        print(f"\n{action}: {len(rows)} examples")

        for feature_index, feature in enumerate(FEATURES):
            values = rows[:, feature_index]

            print(
                f"  {feature:24}"
                f" mean={np.mean(values):.4f}"
                f" min={np.min(values):.4f}"
                f" max={np.max(values):.4f}"
            )

    print("\nNO-RESOURCE OBSERVATION PATTERN")
    print("=" * 75)

    no_resource = (
        (inputs[:, 1] == 1.0)
        & (inputs[:, 2] == 0.0)
        & (inputs[:, 3] == 0.0)
    )

    for action_index, action in enumerate(ACTIONS):
        action_rows = labels == action_index
        count = int(np.sum(action_rows & no_resource))

        print(f"{action:20} {count:6} examples")

    print("\nIDENTICAL INPUTS WITH DIFFERENT LABELS")
    print("=" * 75)

    rounded = np.round(inputs, decimals=8)
    unique_rows, inverse, counts = np.unique(
        rounded,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )

    conflicting_groups = 0
    conflicting_examples = 0

    for group_index, count in enumerate(counts):
        if count < 2:
            continue

        group_labels = labels[inverse == group_index]

        if len(np.unique(group_labels)) > 1:
            conflicting_groups += 1
            conflicting_examples += int(count)

    print(f"Unique input patterns: {len(unique_rows)}")
    print(f"Conflicting input groups: {conflicting_groups}")
    print(f"Examples in conflicting groups: {conflicting_examples}")

    print("\nANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
