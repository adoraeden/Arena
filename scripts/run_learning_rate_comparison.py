from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from arena.experiments.learning_rate_comparison import (
    compare_learning_rates,
)
from arena.visualization.learning_rate_comparison import (
    plot_learning_rate_comparison,
)

LEARNING_RATES = (0.01, 0.05, 0.1, 0.2)
TRAINING_SIZE = 100
EVALUATION_SIZE = 25
EPOCHS = 100
SEED = 42


def main() -> None:
    """Run and save the learning-rate comparison experiment."""

    result = compare_learning_rates(
        learning_rates=LEARNING_RATES,
        training_size=TRAINING_SIZE,
        evaluation_size=EVALUATION_SIZE,
        epochs=EPOCHS,
        seed=SEED,
    )

    results_directory = Path("results")
    results_directory.mkdir(parents=True, exist_ok=True)

    figure = plot_learning_rate_comparison(result)

    graph_path = results_directory / "learning_rate_comparison.png"
    figure.savefig(graph_path, dpi=150, bbox_inches="tight")
    figure.clear()

    report_lines = [
        "# Learning Rate Comparison",
        "",
        "## Experimental configuration",
        "",
        "- Network architecture: 2-16-1",
        f"- Training examples: {TRAINING_SIZE}",
        f"- Evaluation examples: {EVALUATION_SIZE}",
        f"- Epochs: {EPOCHS}",
        f"- Random seed: {SEED}",
        f"- Learning rates: {', '.join(map(str, LEARNING_RATES))}",
        "",
        "## Results",
        "",
        (
    "| Learning rate | Initial training loss | Final training loss | "
    "Initial evaluation loss | Final evaluation loss |"
),
        "|---:|---:|---:|---:|---:|",
    ]

    for rate, experiment in result.experiments.items():
        report_lines.append(
            f"| {rate:g} "
            f"| {experiment.initial_training_loss:.6f} "
            f"| {experiment.final_training_loss:.6f} "
            f"| {experiment.initial_evaluation_loss:.6f} "
            f"| {experiment.final_evaluation_loss:.6f} |"
        )

    lowest_evaluation_rate, lowest_evaluation = min(
        result.experiments.items(),
        key=lambda item: item[1].final_evaluation_loss,
    )

    report_lines.extend(
        [
            "",
            "## Observations",
            "",
            f"- The lowest final evaluation loss in this run was "
            f"{lowest_evaluation.final_evaluation_loss:.6f}, "
            f"using learning rate {lowest_evaluation_rate:g}.",
            "- All experiments used the same random seed, dataset sizes, "
            "network architecture, and epoch count.",
            "- These results describe one controlled run; they do not "
            "establish a universally optimal learning rate.",
            "",
        ]
    )

    report_path = results_directory / "learning_rate_comparison.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Graph saved to: {graph_path}")
    print(f"Experiment report saved to: {report_path}")


if __name__ == "__main__":
    main()