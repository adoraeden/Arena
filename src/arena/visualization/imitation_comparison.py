
import matplotlib.pyplot as plt
import numpy as np

ACTIONS = (
    "SEEK_RESOURCE",
    "AVOID_AGENT",
    "AVOID_BOUNDARY",
    "IDLE",
)


def plot_action_recall_comparison(
    baseline_metrics: dict,
    weighted_metrics: dict,
) -> plt.Figure:
    """Compare raw per-action recall for baseline and weighted models."""

    baseline = baseline_metrics["per_action_recall"]
    weighted = weighted_metrics["per_action_recall"]

    baseline_values = [baseline[action] for action in ACTIONS]
    weighted_values = [weighted[action] for action in ACTIONS]

    positions = np.arange(len(ACTIONS))
    width = 0.36

    figure, axis = plt.subplots(figsize=(11, 6))

    axis.bar(
        positions - width / 2,
        baseline_values,
        width,
        label="Baseline",
    )
    axis.bar(
        positions + width / 2,
        weighted_values,
        width,
        label="Class-weighted",
    )

    axis.set_xticks(positions)
    axis.set_xticklabels(
        ["Seek Resource", "Avoid Agent", "Avoid Boundary", "Idle"]
    )
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Recall")
    axis.set_title("Raw Action Recall: Baseline vs Class-Weighted")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)

    figure.tight_layout()
    return figure


def plot_confusion_matrix_comparison(
    baseline_metrics: dict,
    weighted_metrics: dict,
) -> plt.Figure:
    """Compare row-normalised raw prediction confusion matrices."""

    matrices = (
        np.asarray(baseline_metrics["confusion_matrix"], dtype=float),
        np.asarray(weighted_metrics["confusion_matrix"], dtype=float),
    )

    normalised = []

    for matrix in matrices:
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalised.append(
            np.divide(
                matrix,
                row_totals,
                out=np.zeros_like(matrix),
                where=row_totals != 0,
            )
        )

    figure, axes = plt.subplots(
    1,
    2,
    figsize=(14, 6),
    constrained_layout=True,
)

    titles = ("Baseline", "Class-weighted")
    labels = ["Seek\nResource", "Avoid\nAgent", "Avoid\nBoundary", "Idle"]

    for axis, matrix, title in zip(
        axes,
        normalised,
        titles,
        strict=True,
    ):
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")

        axis.set_title(title)
        axis.set_xlabel("Predicted action")
        axis.set_ylabel("Actual action")
        axis.set_xticks(range(len(ACTIONS)), labels=labels)
        axis.set_yticks(range(len(ACTIONS)), labels=labels)

        for row in range(len(ACTIONS)):
            for column in range(len(ACTIONS)):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]:.1%}",
                    ha="center",
                    va="center",
                )

    figure.colorbar(
        image,
        ax=axes,
        label="Proportion of actual action",
        fraction=0.046,
        pad=0.04,
    )

    figure.suptitle("Raw Prediction Confusion Matrices")

    return figure
