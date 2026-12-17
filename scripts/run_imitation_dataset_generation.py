
import json
from pathlib import Path

import numpy as np

from arena.agents.decision import DecisionType
from arena.experiments.imitation_dataset import (
    count_action_examples,
    generate_imitation_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "results" / "imitation_dataset"

SEED = 42

CONFIGURATION = {
    "training_episode_count": 10,
    "evaluation_episode_count": 3,
    "agents_per_episode": 5,
    "resources_per_episode": 3,
    "episode_duration": 10.0,
    "fixed_delta_time": 1.0 / 60.0,
    "seed": SEED,
    "idle_training_episode_count": 10,
    "idle_evaluation_episode_count": 3,
    "controlled_training_variations": 2,
    "controlled_evaluation_variations": 2,
}

FEATURE_NAMES = [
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


def summarize_split(
    inputs: np.ndarray,
    targets: np.ndarray,
) -> dict:
    """Summarize the dimensions and action distribution of a dataset split."""
    counts = count_action_examples(targets)
    total = len(targets)

    if not np.isfinite(inputs).all():
        raise ValueError("Dataset inputs contain non-finite values.")

    return {
        "examples": total,
        "input_shape": list(inputs.shape),
        "target_shape": list(targets.shape),
        "all_inputs_finite": True,
        "action_counts": {
            action.name: counts[action]
            for action in DecisionType
        },
        "action_percentages": {
            action.name: round(counts[action] / total * 100, 4)
            for action in DecisionType
        },
    }


def main() -> None:
    """Generate, validate and save the imitation-learning dataset."""
    print("Generating ARENA imitation-learning dataset...")

    dataset = generate_imitation_dataset(**CONFIGURATION)

    training_summary = summarize_split(
        dataset.training_inputs,
        dataset.training_targets,
    )

    evaluation_summary = summarize_split(
        dataset.evaluation_inputs,
        dataset.evaluation_targets,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset_path = OUTPUT_DIR / f"imitation_dataset_seed_{SEED}.npz"
    metadata_path = OUTPUT_DIR / f"metadata_seed_{SEED}.json"

    np.savez_compressed(
        dataset_path,
        training_inputs=dataset.training_inputs,
        training_targets=dataset.training_targets,
        evaluation_inputs=dataset.evaluation_inputs,
        evaluation_targets=dataset.evaluation_targets,
    )

    metadata = {
        "project": "ARENA",
        "dataset_type": "Simulation-generated imitation-learning data",
        "teacher_policy": "RuleBasedPolicy",
        "seed": SEED,
        "configuration": CONFIGURATION,
        "features": FEATURE_NAMES,
        "action_order": [
            action.name for action in DecisionType
        ],
        "target_encoding": (
            "Bipolar encoding: selected action = +1, "
            "all other actions = -1."
        ),
        "scenario_sources": {
            "random_training_episodes": 10,
            "random_evaluation_episodes": 3,
            "idle_training_episodes": 10,
            "idle_evaluation_episodes": 3,
            "controlled_training_variations": 2,
            "controlled_evaluation_variations": 2,
            "controlled_scenario_types": 8,
        },
        "training": training_summary,
        "evaluation": evaluation_summary,
        "limitations": [
            "The current RuleBasedPolicy does not use energy_ratio "
            "when choosing actions.",
            "Training and evaluation use the same controlled "
            "scenario templates with different seeded variations.",
            "The evaluation set therefore tests new variations of "
            "known scenario types, not entirely unseen scenario families.",
        ],
    }

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nDATASET SAVED")
    print(f"Dataset:  {dataset_path}")
    print(f"Metadata: {metadata_path}")

    print("\nTRAINING:", training_summary["examples"], "examples")
    print("EVALUATION:", evaluation_summary["examples"], "examples")


if __name__ == "__main__":
    main()
