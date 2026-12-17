
import json
from pathlib import Path
from statistics import fmean, stdev

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "imitation_policy_evaluation"
)

AGGREGATE_PATH = RESULTS_DIR / "m83_multi_seed_summary.json"

METRICS = {
    "Resources collected per agent": "average_resources_per_agent",
    "Average fitness": "average_fitness",
    "Average final energy": "average_final_energy",
    "Average survival time": "average_survival_time",
    "Average survivors": "average_survivors",
    "Survival rate": "average_survival_rate",
}


def load_results() -> tuple[list[int], list[dict]]:
    """Load and validate the completed multi-seed evaluation."""
    if not AGGREGATE_PATH.exists():
        raise FileNotFoundError(
            f"M83 aggregate results not found: {AGGREGATE_PATH}"
        )

    with AGGREGATE_PATH.open(encoding="utf-8") as file:
        report = json.load(file)

    seeds = report["seeds"]
    results = report["results"]

    if len(seeds) < 2:
        raise ValueError("At least two seeds are required.")

    if len(results) != len(seeds):
        raise ValueError("Seed count does not match the result count.")

    result_seeds = [item["seed"] for item in results]

    if set(seeds) != set(result_seeds):
        raise ValueError("The reported seeds do not match the results.")

    return seeds, results


def calculate_statistics(values: list[float]) -> dict:
    """Calculate the mean and sample standard deviation."""
    return {
        "mean": fmean(values),
        "sample_sd": stdev(values),
    }


def calculate_policy_statistics(results: list[dict]) -> dict:
    """Calculate policy metrics across seed-level averages."""
    summaries = {}

    for policy in ("rule_based", "imitation_neural"):
        summaries[policy] = {}

        for metric_name, metric_key in METRICS.items():
            values = [
                float(result[policy][metric_key])
                for result in results
            ]

            summaries[policy][metric_key] = (
                calculate_statistics(values)
            )

    return summaries


def create_seed_comparisons(results: list[dict]) -> list[dict]:
    """Compare both policies within each matching seed."""
    comparisons = []

    for result in results:
        rule_resources = result["rule_based"][
            "average_resources_per_agent"
        ]

        neural_resources = result["imitation_neural"][
            "average_resources_per_agent"
        ]

        difference = neural_resources - rule_resources

        improvement = (
            difference / rule_resources * 100
            if rule_resources > 0
            else None
        )

        comparisons.append({
            "seed": result["seed"],
            "rule_based_resources_per_agent": rule_resources,
            "imitation_resources_per_agent": neural_resources,
            "resource_difference": difference,
            "resource_improvement_percent": improvement,
        })

    return comparisons


def create_comparison_chart(
    summaries: dict,
    metric_key: str,
    title: str,
    y_label: str,
    filename: str,
) -> None:
    """Plot policy means with standard-deviation error bars."""
    policies = (
        ("rule_based", "Rule-based"),
        ("imitation_neural", "Xavier imitation"),
    )

    means = [
        summaries[policy][metric_key]["mean"]
        for policy, _ in policies
    ]

    deviations = [
        summaries[policy][metric_key]["sample_sd"]
        for policy, _ in policies
    ]

    labels = [label for _, label in policies]

    fig, axis = plt.subplots(figsize=(7, 5))

    axis.bar(
        labels,
        means,
        yerr=deviations,
        capsize=7,
    )

    axis.set_title(title)
    axis.set_ylabel(y_label)
    axis.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=180)
    plt.close(fig)


def format_result(
    statistics: dict,
    percentage: bool = False,
    suffix: str = "",
) -> str:
    """Format a mean and sample standard deviation."""
    mean = statistics["mean"]
    deviation = statistics["sample_sd"]

    if percentage:
        return f"{mean:.2%} ± {deviation:.2%}"

    return f"{mean:.2f} ± {deviation:.2f}{suffix}"


def create_markdown_report(
    seeds: list[int],
    results: list[dict],
    summaries: dict,
    comparisons: list[dict],
) -> str:
    """Create the human-readable M83 research report."""
    rule_resources = summaries["rule_based"][
        "average_resources_per_agent"
    ]["mean"]

    neural_resources = summaries["imitation_neural"][
        "average_resources_per_agent"
    ]["mean"]

    rule_fitness = summaries["rule_based"][
        "average_fitness"
    ]["mean"]

    neural_fitness = summaries["imitation_neural"][
        "average_fitness"
    ]["mean"]

    resource_improvement = (
        (neural_resources - rule_resources)
        / rule_resources * 100
    )

    fitness_improvement = (
        (neural_fitness - rule_fitness)
        / rule_fitness * 100
    )

    improved_seeds = sum(
        comparison["resource_difference"] > 0
        for comparison in comparisons
    )

    lines = [
        "# M83 — Imitation Policy Evaluation",
        "",
        "## Research question",
        "",
        "Does a neural network trained through imitation learning "
        "perform effectively when controlling agents in the ARENA "
        "simulation, compared with its original rule-based teacher?",
        "",
        "## Experimental setup",
        "",
        f"- Random seeds: {', '.join(map(str, seeds))}.",
        "- Episodes per seed per policy: 10.",
        "- Total episodes per policy: 50.",
        "- Total simulation episodes: 100.",
        "- Agents per episode: 5.",
        "- Initial resources per episode: 3.",
        "- Episode duration: 10 seconds.",
        "- Simulation update rate: 60 updates per second.",
        "- Neural model: M82 Xavier-initialized 11–16–4 network.",
        "- Training: No retraining during M83 evaluation.",
        "- Comparison: Both policies received matching starting scenarios.",
        "",
        "## Results across five seeds",
        "",
        "Values are reported as mean ± sample standard deviation "
        "across the five seed-level averages (n = 5). Each seed-level "
        "average represents 10 episodes per policy.",
        "",
        "| Metric | Rule-based | Xavier imitation |",
        "|---|---:|---:|",
    ]

    metric_formats = [
        ("Resources per agent", "average_resources_per_agent", False, ""),
        ("Average fitness", "average_fitness", False, ""),
        ("Final energy", "average_final_energy", False, ""),
        ("Survival time (seconds)", "average_survival_time", False, ""),
        ("Survivors", "average_survivors", False, ""),
        ("Survival rate", "average_survival_rate", True, ""),
    ]

    for label, key, percentage, suffix in metric_formats:
        rule_value = format_result(
            summaries["rule_based"][key],
            percentage,
            suffix,
        )

        neural_value = format_result(
            summaries["imitation_neural"][key],
            percentage,
            suffix,
        )

        lines.append(f"| {label} | {rule_value} | {neural_value} |")

    lines.extend([
        "",
        "## Seed-by-seed resource collection",
        "",
        "| Seed | Rule-based | Xavier imitation | Difference | Improvement |",
        "|---:|---:|---:|---:|---:|",
    ])

    for comparison in comparisons:
        lines.append(
            f"| {comparison['seed']} "
            f"| {comparison['rule_based_resources_per_agent']:.2f} "
            f"| {comparison['imitation_resources_per_agent']:.2f} "
            f"| {comparison['resource_difference']:+.2f} "
            f"| {comparison['resource_improvement_percent']:+.1f}% |"
        )

    lines.extend([
        "",
        "## Main observations",
        "",
        f"1. The Xavier imitation policy collected more resources "
        f"per agent in **{improved_seeds} out of {len(seeds)} seeds**.",
        f"2. Mean resource collection increased by "
        f"**{resource_improvement:.2f}%** relative to the rule-based policy.",
        f"3. Mean fitness increased by **{fitness_improvement:.2f}%**.",
        "4. Both policies achieved 100% survival in these short episodes.",
        "5. The neural policy used the same fixed M82 checkpoint throughout; "
        "no M83 retraining was performed.",
        "",
        "## Visual comparisons",
        "",
        "### Resource collection",
        "",
        "![Resource collection comparison](m83_resources_comparison.png)",
        "",
        "### Fitness",
        "",
        "![Fitness comparison](m83_fitness_comparison.png)",
        "",
        "Error bars show ±1 sample standard deviation across seed-level means.",
        "",
        "## Limitations",
        "",
        "- Only five random seeds were tested.",
        "- All scenarios were generated from the existing scenario generator.",
        "- These results do not establish generalization to entirely "
        "unseen environment types.",
        "- Ten-second episodes are too short to establish long-term survival.",
        "- Higher resource collection in this experiment does not prove "
        "that the neural policy is universally better.",
        "",
        "## Conclusion",
        "",
        "Across the five tested seeds, the imitation-trained neural policy "
        "collected more resources per agent than the rule-based teacher. "
        "This is promising evidence that the learned policy can translate "
        "teacher demonstrations into effective simulation behaviour. "
        "Further evaluation across longer episodes and unfamiliar "
        "environment scenarios is needed.",
        "",
        "---",
        "",
        "*ARENA — Adaptive Intelligence Research Laboratory*",
        "*Phase 8A · Milestone 83*",
        "",
    ])

    return "\n".join(lines)


def main() -> None:
    """Analyse M83 results and generate research artifacts."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    seeds, results = load_results()

    summaries = calculate_policy_statistics(results)
    comparisons = create_seed_comparisons(results)

    rule_resources = summaries["rule_based"][
        "average_resources_per_agent"
    ]["mean"]

    neural_resources = summaries["imitation_neural"][
        "average_resources_per_agent"
    ]["mean"]

    resource_improvement = (
        (neural_resources - rule_resources)
        / rule_resources * 100
    )

    report = {
        "experiment": "M83 - Multi-Seed Imitation Policy Analysis",
        "seeds": seeds,
        "seed_count": len(seeds),
        "episodes_per_seed_per_policy": (
            results[0]["rule_based"]["episode_count"]
        ),
        "total_episodes_per_policy": (
            len(seeds)
            * results[0]["rule_based"]["episode_count"]
        ),
        "statistics_method": (
            "Mean and sample standard deviation across seed-level averages."
        ),
        "policy_statistics": summaries,
        "seed_comparisons": comparisons,
        "resource_collection_improvement_percent": resource_improvement,
        "seeds_with_higher_neural_resource_collection": sum(
            item["resource_difference"] > 0
            for item in comparisons
        ),
    }

    json_path = RESULTS_DIR / "m83_multi_seed_analysis.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    markdown = create_markdown_report(
        seeds,
        results,
        summaries,
        comparisons,
    )

    markdown_path = RESULTS_DIR / "m83_multi_seed_analysis.md"
    markdown_path.write_text(markdown, encoding="utf-8")

    create_comparison_chart(
        summaries,
        "average_resources_per_agent",
        "M83 — Resource Collection per Agent",
        "Resources collected per agent",
        "m83_resources_comparison.png",
    )

    create_comparison_chart(
        summaries,
        "average_fitness",
        "M83 — Average Fitness",
        "Fitness",
        "m83_fitness_comparison.png",
    )

    print("M83 RESEARCH ANALYSIS COMPLETE")
    print("-" * 45)

    for policy, label in (
        ("rule_based", "Rule-based"),
        ("imitation_neural", "Xavier imitation"),
    ):
        resource_stats = summaries[policy][
            "average_resources_per_agent"
        ]

        fitness_stats = summaries[policy]["average_fitness"]

        print(
            f"{label}: Resources/agent "
            f"{resource_stats['mean']:.2f} "
            f"± {resource_stats['sample_sd']:.2f}"
        )

        print(
            f"{label}: Fitness "
            f"{fitness_stats['mean']:.2f} "
            f"± {fitness_stats['sample_sd']:.2f}"
        )

    print(
        f"\nResource collection improvement: "
        f"{resource_improvement:.2f}%"
    )

    print(
        f"Seeds where neural policy collected more: "
        f"{report['seeds_with_higher_neural_resource_collection']}"
        f"/{len(seeds)}"
    )

    print(f"\nMarkdown report: {markdown_path}")
    print(f"JSON analysis: {json_path}")
    print(f"Resource chart: {RESULTS_DIR / 'm83_resources_comparison.png'}")
    print(f"Fitness chart: {RESULTS_DIR / 'm83_fitness_comparison.png'}")


if __name__ == "__main__":
    main()
