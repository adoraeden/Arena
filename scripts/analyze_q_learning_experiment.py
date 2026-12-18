
import json
from pathlib import Path
from statistics import fmean, stdev

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results" / "q_learning_training"

AGGREGATE_PATH = (
    RESULTS_DIR / "m86_q_learning_training_summary.json"
)

BLOCK_SIZE = 10

WINDOWS = {
    "Early training (episodes 1–20)": (1, 20),
    "Middle training (episodes 41–60)": (41, 60),
    "Late training (episodes 81–100)": (81, 100),
}

METRICS = {
    "Mean reward": "total_reward",
    "Resources collected": "resources_collected",
    "Survival time (seconds)": "survival_time",
    "Survival rate": "agent_survived",
}


def load_results() -> tuple[dict, list[dict]]:
    """Load and validate the aggregate training results."""
    if not AGGREGATE_PATH.exists():
        raise FileNotFoundError(
            f"Training results not found: {AGGREGATE_PATH}"
        )

    with AGGREGATE_PATH.open(encoding="utf-8") as file:
        report = json.load(file)

    seeds = report.get("seeds")
    runs = report.get("runs")

    if not isinstance(seeds, list) or not isinstance(runs, list):
        raise ValueError("The aggregate report is missing seeds or runs.")

    if len(seeds) < 2:
        raise ValueError("At least two independent seeds are required.")

    if len(seeds) != len(runs):
        raise ValueError("Seed count does not match the run count.")

    run_seeds = [run.get("seed") for run in runs]

    if len(set(run_seeds)) != len(run_seeds):
        raise ValueError("Duplicate training seeds were found.")

    if set(seeds) != set(run_seeds):
        raise ValueError("Reported seeds do not match the training runs.")

    episode_count = report["configuration"]["episode_count"]

    for run in runs:
        episodes = run.get("episodes", [])

        if len(episodes) != episode_count:
            raise ValueError(
                f"Seed {run['seed']} has an unexpected episode count."
            )

        episode_numbers = [
            episode["episode_number"] for episode in episodes
        ]

        if episode_numbers != list(range(1, episode_count + 1)):
            raise ValueError(
                f"Seed {run['seed']} has missing or unordered episodes."
            )

        for episode in episodes:
            for metric_key in METRICS.values():
                if metric_key not in episode:
                    raise ValueError(
                        f"Episode is missing metric: {metric_key}"
                    )

    return report, runs


def calculate_statistics(values: list[float]) -> dict:
    """Calculate mean and sample standard deviation."""
    if len(values) < 2:
        raise ValueError("At least two values are required.")

    return {
        "mean": fmean(values),
        "sample_sd": stdev(values),
    }


def calculate_window_statistics(
    runs: list[dict],
) -> dict:
    """Compare early, middle and late training across seeds."""
    results = {}

    for window_name, (start, end) in WINDOWS.items():
        results[window_name] = {}

        for metric_name, metric_key in METRICS.items():
            seed_averages = []

            for run in runs:
                selected = [
                    episode
                    for episode in run["episodes"]
                    if start <= episode["episode_number"] <= end
                ]

                if not selected:
                    raise ValueError(
                        f"No episodes found for {window_name}."
                    )

                values = [
                    float(episode[metric_key])
                    for episode in selected
                ]

                seed_averages.append(fmean(values))

            results[window_name][metric_key] = (
                calculate_statistics(seed_averages)
            )

    return results


def calculate_block_statistics(
    runs: list[dict],
    episode_count: int,
) -> dict:
    """Calculate average performance in consecutive episode blocks."""
    results = {}

    for start in range(1, episode_count + 1, BLOCK_SIZE):
        end = min(start + BLOCK_SIZE - 1, episode_count)

        results[f"{start}-{end}"] = {}

        for metric_name, metric_key in METRICS.items():
            seed_averages = []

            for run in runs:
                selected = [
                    episode
                    for episode in run["episodes"]
                    if start <= episode["episode_number"] <= end
                ]

                values = [
                    float(episode[metric_key])
                    for episode in selected
                ]

                seed_averages.append(fmean(values))

            results[f"{start}-{end}"][metric_key] = (
                calculate_statistics(seed_averages)
            )

    return results


def create_progression_chart(
    block_statistics: dict,
    metric_key: str,
    title: str,
    y_label: str,
    filename: str,
) -> None:
    """Plot mean performance across seeds for each episode block."""
    labels = list(block_statistics)

    means = [
        block_statistics[label][metric_key]["mean"]
        for label in labels
    ]

    deviations = [
        block_statistics[label][metric_key]["sample_sd"]
        for label in labels
    ]

    fig, axis = plt.subplots(figsize=(10, 5))

    axis.errorbar(
        labels,
        means,
        yerr=deviations,
        marker="o",
        capsize=4,
    )

    axis.set_title(title)
    axis.set_xlabel("Training episode block")
    axis.set_ylabel(y_label)
    axis.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=180)
    plt.close(fig)


def create_markdown_report(
    report: dict,
    window_statistics: dict,
    block_statistics: dict,
) -> str:
    """Create a human-readable training analysis report."""
    lines = [
        "# M86 — Tabular Q-Learning Training Analysis",
        "",
        "## Research question",
        "",
        "How does an agent's measured performance change during "
        "repeated training with tabular Q-learning in ARENA?",
        "",
        "## Experimental configuration",
        "",
        f"- Random seeds: {', '.join(map(str, report['seeds']))}.",
        f"- Training episodes per seed: "
        f"{report['configuration']['episode_count']}.",
        f"- Total training episodes: {report['total_training_episodes']}.",
        f"- Agents per episode: "
        f"{report['configuration']['agents_per_episode']}.",
        f"- Resources per episode: "
        f"{report['configuration']['resources_per_episode']}.",
        f"- Simulation steps per episode: "
        f"{report['configuration']['episode_steps']}.",
        "- Learning rate: 0.1.",
        "- Discount factor: 0.99.",
        f"- Initial exploration rate: "
        f"{report['epsilon_configuration']['initial_epsilon']}.",
        f"- Exploration decay: "
        f"{report['epsilon_configuration']['decay_rate']}.",
        "",
        "## Performance across training stages",
        "",
        "Values are mean ± sample standard deviation across "
        "the independent seed-level averages (n = "
        f"{len(report['seeds'])}).",
        "",
        "| Training stage | Reward | Resources | Survival time | Survival rate |",
        "|---|---:|---:|---:|---:|",
    ]

    for window_name, metrics in window_statistics.items():
        reward = metrics["total_reward"]
        resources = metrics["resources_collected"]
        survival = metrics["survival_time"]
        survival_rate = metrics["agent_survived"]

        lines.append(
            f"| {window_name} "
            f"| {reward['mean']:.2f} ± {reward['sample_sd']:.2f} "
            f"| {resources['mean']:.2f} ± {resources['sample_sd']:.2f} "
            f"| {survival['mean']:.2f} ± {survival['sample_sd']:.2f} "
            f"| {survival_rate['mean']:.2%} ± "
            f"{survival_rate['sample_sd']:.2%} |"
        )

    lines.extend([
        "",
        "## Episode-by-episode progression",
        "",
        "Each point represents the average of a ten-episode block. "
        "Error bars show ±1 sample standard deviation across seeds.",
        "",
        "### Reward progression",
        "",
        "![Reward progression](m86_reward_progression.png)",
        "",
        "### Resource collection progression",
        "",
        "![Resource progression](m86_resource_progression.png)",
        "",
        "## Interpretation notes",
        "",
        "- These measurements come from training episodes, not "
        "held-out evaluation.",
        "- Exploration continues during training, so the recorded "
        "behaviour includes exploratory actions.",
        "- The survival reward contributes to total reward.",
        "- Performance averages alone do not establish that the "
        "agent learned a better policy.",
        "- Q-table snapshots were not recorded, so this analysis "
        "does not measure individual Q-value changes.",
        "",
        "## Limitations",
        "",
        "- Five random seeds were tested.",
        "- Each episode used one learning agent and three resources.",
        "- The training environment uses the existing scenario generator.",
        "- No separate evaluation on unseen scenarios was conducted.",
        "- No comparison between different learning rates was conducted.",
        "",
        "## Conclusion",
        "",
        "This experiment records the performance of tabular Q-learning "
        "across 500 training episodes and five independent random seeds. "
        "Changes across training stages can indicate performance trends, "
        "but a separate evaluation with learning and exploration disabled "
        "is required to assess the learned policy.",
        "",
        "---",
        "",
        "*ARENA — Adaptive Intelligence Research Laboratory*",
        "*Phase 8B · Milestone 86*",
        "",
    ])

    return "\n".join(lines)


def main() -> None:
    """Analyse training data and generate research artifacts."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    report, runs = load_results()

    window_statistics = calculate_window_statistics(runs)

    block_statistics = calculate_block_statistics(
        runs,
        report["configuration"]["episode_count"],
    )

    analysis_report = {
        "experiment": "M86 - Tabular Q-Learning Training Analysis",
        "seeds": report["seeds"],
        "seed_count": len(report["seeds"]),
        "total_training_episodes": report["total_training_episodes"],
        "statistics_method": (
            "Mean and sample standard deviation across seed-level averages."
        ),
        "window_statistics": window_statistics,
        "block_statistics": block_statistics,
    }

    json_path = (
        RESULTS_DIR / "m86_q_learning_training_analysis.json"
    )

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(analysis_report, file, indent=4)

    markdown = create_markdown_report(
        report,
        window_statistics,
        block_statistics,
    )

    markdown_path = (
        RESULTS_DIR / "m86_q_learning_training_analysis.md"
    )

    markdown_path.write_text(markdown, encoding="utf-8")

    create_progression_chart(
        block_statistics,
        "total_reward",
        "M86 — Reward During Q-Learning Training",
        "Mean total reward",
        "m86_reward_progression.png",
    )

    create_progression_chart(
        block_statistics,
        "resources_collected",
        "M86 — Resource Collection During Training",
        "Mean resources collected",
        "m86_resource_progression.png",
    )

    print("M86 Q-LEARNING ANALYSIS COMPLETE")
    print("-" * 45)

    for window_name, metrics in window_statistics.items():
        reward = metrics["total_reward"]
        resources = metrics["resources_collected"]

        print(f"\n{window_name}")
        print(
            f"Mean reward: {reward['mean']:.2f} "
            f"± {reward['sample_sd']:.2f}"
        )
        print(
            f"Mean resources: {resources['mean']:.2f} "
            f"± {resources['sample_sd']:.2f}"
        )

    print(f"\nMarkdown report: {markdown_path}")
    print(f"JSON analysis: {json_path}")
    print(
        f"Reward chart: "
        f"{RESULTS_DIR / 'm86_reward_progression.png'}"
    )
    print(
        f"Resource chart: "
        f"{RESULTS_DIR / 'm86_resource_progression.png'}"
    )


if __name__ == "__main__":
    main()
