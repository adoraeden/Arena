from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from arena.experiments.learning_rate_robustness import (
    run_learning_rate_robustness,
)
from arena.visualization.learning_rate_robustness import (
    plot_learning_rate_robustness,
)

LEARNING_RATES = (0.01, 0.05, 0.1, 0.2)
SEEDS = (42, 123, 7, 99, 2026)

TRAINING_SIZE = 100
EVALUATION_SIZE = 25
EPOCHS = 100


def main() -> None:
    """Run and save the multi-seed robustness experiment."""

    result = run_learning_rate_robustness(
        learning_rates=LEARNING_RATES,
        seeds=SEEDS,
        training_size=TRAINING_SIZE,
        evaluation_size=EVALUATION_SIZE,
        epochs=EPOCHS,
    )

    results_directory = Path("results")
    results_directory.mkdir(parents=True, exist_ok=True)

    figure = plot_learning_rate_robustness(result)

    graph_path = results_directory / "learning_rate_robustness.png"

    figure.savefig(
        graph_path,
        dpi=150,
        bbox_inches="tight",
    )
    figure.clear()

    report_lines = [
        "# Multi-Seed Learning-Rate Robustness",
        "",
        "## Experimental configuration",
        "",
        "- Network architecture: 2-16-1",
        "- Trainable parameters: 65",
        f"- Training examples per seed: {TRAINING_SIZE}",
        f"- Evaluation examples per seed: {EVALUATION_SIZE}",
        f"- Epochs: {EPOCHS}",
        f"- Random seeds: {', '.join(map(str, SEEDS))}",
        f"- Learning rates: {', '.join(map(str, LEARNING_RATES))}",
        f"- Total experiments: {len(SEEDS) * len(LEARNING_RATES)}",
        "- Standard deviation: sample standard deviation (ddof=1)",
        "",
        "## Aggregate results",
        "",
        (
        "| Learning rate | Mean training loss | Training loss SD | "
        "Mean evaluation loss | Evaluation loss SD |"
),
        "|---:|---:|---:|---:|---:|",
    ]

    for rate, statistics in result.summary_by_learning_rate.items():
        report_lines.append(
            f"| {rate:g} "
            f"| {statistics.mean_final_training_loss:.6f} "
            f"| {statistics.std_final_training_loss:.6f} "
            f"| {statistics.mean_final_evaluation_loss:.6f} "
            f"| {statistics.std_final_evaluation_loss:.6f} |"
        )

    report_lines.extend(
        [
            "",
            "## Individual experiment results",
            "",
            "| Seed | Learning rate | Final training loss | Final evaluation loss |",
            "|---:|---:|---:|---:|",
        ]
    )

    for seed, comparison in result.experiments_by_seed.items():
        for rate, experiment in comparison.experiments.items():
            report_lines.append(
                f"| {seed} "
                f"| {rate:g} "
                f"| {experiment.final_training_loss:.6f} "
                f"| {experiment.final_evaluation_loss:.6f} |"
            )

    best_rate, best_statistics = min(
        result.summary_by_learning_rate.items(),
        key=lambda item: item[1].mean_final_evaluation_loss,
    )

    report_lines.extend(
        [
            "",
            "## Observations",
            "",
            f"- Lowest mean evaluation loss: "
            f"{best_statistics.mean_final_evaluation_loss:.6f} "
            f"at learning rate {best_rate:g}.",
            "- A lower evaluation-loss standard deviation indicates "
            "less variation across the tested seeds.",
            "- Results describe five selected seeds and do not establish "
            "universal learning-rate performance.",
            "",
        ]
    )

    report_path = results_directory / "learning_rate_robustness.md"

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print(f"Graph saved to: {graph_path}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()