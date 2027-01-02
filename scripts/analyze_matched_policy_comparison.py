
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "policy_evaluation"
    / "m88_matched_comparison"
    / "m88_matched_policy_comparison.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "policy_evaluation"
    / "m88_matched_comparison"
)

GRAPHS_DIR = OUTPUT_DIR / "graphs"

ACTION_ORDER = (
    "seek_resource",
    "avoid_agent",
    "avoid_boundary",
    "idle",
)

POLICY_LABELS = {
    "rule_based": "Rule-based",
    "random": "Random",
    "imitation_seed_42": "Imitation",
    "dqn_seed_42": "DQN",
    "q_learning_seed_7": "Q-learning 7",
    "q_learning_seed_42": "Q-learning 42",
    "q_learning_seed_99": "Q-learning 99",
    "q_learning_seed_123": "Q-learning 123",
    "q_learning_seed_2026": "Q-learning 2026",
}


def load_report() -> dict[str, Any]:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(
            f"M88 evaluation report not found: {INPUT_PATH}"
        )

    return json.loads(INPUT_PATH.read_text(encoding="utf-8"))


def save_figure(fig: plt.Figure, filename: str) -> None:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        GRAPHS_DIR / filename,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def get_policy_means(
    policies: dict[str, Any],
) -> dict[str, float]:
    return {
        policy_id: result["summary"]["mean_resources_collected"]
        for policy_id, result in policies.items()
    }


def create_performance_graph(
    policies: dict[str, Any],
) -> None:
    """Compare overall performance, aggregating Q-learning seeds."""

    selected = [
        "rule_based",
        "random",
        "imitation_seed_42",
        "dqn_seed_42",
    ]

    means = [
        policies[key]["summary"]["mean_resources_collected"]
        for key in selected
    ]
    deviations = [
        policies[key]["summary"]["sample_std_resources_collected"]
        for key in selected
    ]

    q_learning_means = [
        result["summary"]["mean_resources_collected"]
        for key, result in policies.items()
        if key.startswith("q_learning_seed_")
    ]

    if q_learning_means:
        selected.append("q_learning_aggregate")
        means.append(float(np.mean(q_learning_means)))
        deviations.append(
            float(np.std(q_learning_means, ddof=1))
            if len(q_learning_means) > 1
            else 0.0
        )

    labels = [
        "Rule-based",
        "Random",
        "Imitation",
        "DQN",
        "Q-learning\n(mean across seeds)",
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    positions = np.arange(len(selected))

    ax.bar(
        positions,
        means,
        yerr=deviations,
        capsize=5,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean resources collected")
    ax.set_title(
        "M88 — Matched Policy Performance\n"
        "Error bars show within-checkpoint episode standard deviation "
        "for individual policies; Q-learning shows across-seed "
        "standard deviation."
    )
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "policy_performance.png")


def create_paired_difference_graph(
    policies: dict[str, Any],
) -> None:
    """Show per-scenario resource differences against rule-based."""

    selected = [
        key
        for key in policies
        if key != "rule_based"
    ]

    labels = []
    differences = []

    baseline = {
        episode["scenario_id"]: episode["resources_collected"]
        for episode in policies["rule_based"]["episodes"]
    }

    for policy_id in selected:
        episodes = policies[policy_id]["episodes"]

        values = [
            episode["resources_collected"]
            - baseline[episode["scenario_id"]]
            for episode in episodes
        ]

        labels.append(POLICY_LABELS.get(policy_id, policy_id))
        differences.append(values)

    fig, ax = plt.subplots(figsize=(13, 7))
    ax.boxplot(
        differences,
        tick_labels=labels,
        showmeans=True,
    )
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_ylabel(
        "Resource difference compared with rule-based"
    )
    ax.set_title(
        "M88 — Paired Scenario Resource Differences"
    )
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "paired_resource_differences.png")


def create_q_learning_variability_graph(
    policies: dict[str, Any],
) -> dict[str, Any]:
    """Compare performance variation across Q-learning checkpoints."""

    q_learning = {
        key: result
        for key, result in policies.items()
        if key.startswith("q_learning_seed_")
    }

    if not q_learning:
        return {}

    labels = []
    means = []
    deviations = []

    for policy_id, result in sorted(q_learning.items()):
        labels.append(POLICY_LABELS.get(policy_id, policy_id))
        means.append(
            result["summary"]["mean_resources_collected"]
        )
        deviations.append(
            result["summary"]["sample_std_resources_collected"]
        )

    fig, ax = plt.subplots(figsize=(10, 6))
    positions = np.arange(len(labels))

    ax.bar(
        positions,
        means,
        yerr=deviations,
        capsize=5,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean resources collected")
    ax.set_title(
        "M88 — Q-learning Checkpoint Variability\n"
        "Error bars show episode-level standard deviation."
    )
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "q_learning_seed_variability.png")

    seed_means = np.asarray(means, dtype=float)

    return {
        "checkpoint_count": len(means),
        "mean_of_checkpoint_means": float(np.mean(seed_means)),
        "sample_std_across_checkpoint_means": (
            float(np.std(seed_means, ddof=1))
            if len(seed_means) > 1
            else 0.0
        ),
        "minimum_checkpoint_mean": float(np.min(seed_means)),
        "maximum_checkpoint_mean": float(np.max(seed_means)),
        "checkpoint_means": {
            label: mean
            for label, mean in zip(labels, means)
        },
    }


def create_action_distribution_graph(
    policies: dict[str, Any],
) -> None:
    """Compare the proportion of each action used by every policy."""

    labels = []
    distributions = []

    for policy_id, result in policies.items():
        action_counts = result["summary"]["total_action_counts"]
        total_actions = sum(action_counts.values())

        if total_actions == 0:
            proportions = [0.0] * len(ACTION_ORDER)
        else:
            proportions = [
                action_counts.get(action, 0) / total_actions
                for action in ACTION_ORDER
            ]

        labels.append(POLICY_LABELS.get(policy_id, policy_id))
        distributions.append(proportions)

    values = np.asarray(distributions, dtype=float)

    fig, ax = plt.subplots(figsize=(12, 7))
    positions = np.arange(len(labels))
    bottom = np.zeros(len(labels))

    for index, action in enumerate(ACTION_ORDER):
        heights = values[:, index]

        ax.bar(
            positions,
            heights,
            bottom=bottom,
            label=action.replace("_", " ").title(),
        )
        bottom += heights

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Proportion of actions")
    ax.set_ylim(0, 1)
    ax.set_title("M88 — Policy Action Distributions")
    ax.legend(title="Action")
    ax.grid(axis="y", alpha=0.3)

    save_figure(fig, "policy_action_distributions.png")


def main() -> None:
    report = load_report()
    policies = report["policies"]

    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    create_performance_graph(policies)
    create_paired_difference_graph(policies)

    q_learning_summary = create_q_learning_variability_graph(
        policies
    )

    create_action_distribution_graph(policies)

    derived_summary = {
        "experiment": report["experiment"],
        "source_report": str(INPUT_PATH.relative_to(PROJECT_ROOT)),
        "scenario_count": report["configuration"]["scenario_count"],
        "policy_mean_resources": get_policy_means(policies),
        "q_learning_across_checkpoints": q_learning_summary,
        "integrity": report["integrity"],
    }

    summary_path = OUTPUT_DIR / "m88_analysis_summary.json"
    summary_path.write_text(
        json.dumps(derived_summary, indent=2),
        encoding="utf-8",
    )

    print("M88 analysis complete.")
    print(f"Graphs: {GRAPHS_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Summary: {summary_path.relative_to(PROJECT_ROOT)}")

    for graph in sorted(GRAPHS_DIR.glob("*.png")):
        print(f"  - {graph.name}")

    print("\nQ-learning aggregate:")
    print(json.dumps(q_learning_summary, indent=2))


if __name__ == "__main__":
    main()
