
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from arena.visualization.imitation_comparison import (
    plot_action_recall_comparison,
    plot_confusion_matrix_comparison,
)

RESULTS_DIRECTORY = Path("results/imitation_training")

BASELINE_REPORT = RESULTS_DIRECTORY / "imitation_training_seed_42.json"
WEIGHTED_REPORT = (
    RESULTS_DIRECTORY / "class_weighted_imitation_seed_42.json"
)


def load_report(path: Path) -> dict:
    """Load an imitation-learning experiment report."""

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    """Generate baseline versus class-weighted comparison graphs."""

    baseline_report = load_report(BASELINE_REPORT)
    weighted_report = load_report(WEIGHTED_REPORT)

    baseline_metrics = weighted_report["baseline_raw_metrics"]
    weighted_metrics = weighted_report["class_weighted_raw_metrics"]

    output_directory = Path("results")
    output_directory.mkdir(parents=True, exist_ok=True)

    figures = (
        (
            plot_action_recall_comparison(
                baseline_metrics,
                weighted_metrics,
            ),
            output_directory / "imitation_action_recall_comparison.png",
        ),
        (
            plot_confusion_matrix_comparison(
                baseline_metrics,
                weighted_metrics,
            ),
            output_directory / "imitation_confusion_matrices.png",
        ),
    )

    for figure, path in figures:
        figure.savefig(path, dpi=180, bbox_inches="tight")
        figure.clear()
        print(f"Graph saved: {path}")

    print("\nImitation comparison visualisation complete.")
    print(f"Baseline evaluation MSE: {baseline_report['final_evaluation_mse']:.6f}")
    print(
        "Class-weighted evaluation MSE: "
        f"{weighted_report['final_evaluation_mse']:.6f}"
    )


if __name__ == "__main__":
    main()
