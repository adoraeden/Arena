import matplotlib.pyplot as plt
import numpy as np

from arena.experiments.learning_rate_robustness import (
    LearningRateRobustnessResult,
)


def plot_learning_rate_robustness(
    result: LearningRateRobustnessResult,
) -> plt.Figure:
    """Plot average learning curves and variability across random seeds."""

    if not result.experiments_by_seed:
        raise ValueError("At least one seed experiment is required.")

    comparisons = list(result.experiments_by_seed.values())

    if len(comparisons) < 2:
        raise ValueError("At least two seed experiments are required.")

    learning_rates = tuple(comparisons[0].experiments)

    if not learning_rates:
        raise ValueError("At least one learning rate is required.")

    for comparison in comparisons:
        if tuple(comparison.experiments) != learning_rates:
            raise ValueError(
                "All seeds must contain the same learning rates."
            )

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))

    # High-contrast, colorblind-friendly palette so curves/bands stay distinct.
    palette = [
        "#0072B2",  # blue
        "#D55E00",  # vermillion
        "#009E73",  # green
        "#CC79A7",  # rose/purple
        "#E69F00",  # amber (fallback for extra rates)
        "#56B4E9",  # sky blue (fallback)
    ]

    for index, rate in enumerate(learning_rates):
        training_histories = []
        evaluation_histories = []

        for comparison in comparisons:
            experiment = comparison.experiments[rate]

            if (
                len(experiment.loss_history)
                != len(experiment.evaluation_loss_history)
            ):
                raise ValueError(
                    "Training and evaluation histories must have equal lengths."
                )

            if not experiment.loss_history:
                raise ValueError("Loss histories cannot be empty.")

            training_histories.append(
                [
                    experiment.initial_training_loss,
                    *experiment.loss_history,
                ]
            )

            evaluation_histories.append(
                [
                    experiment.initial_evaluation_loss,
                    *experiment.evaluation_loss_history,
                ]
            )

        if (
            len({len(history) for history in training_histories}) != 1
            or len({len(history) for history in evaluation_histories}) != 1
        ):
            raise ValueError("All experiments must have equal history lengths.")

        training_values = np.asarray(training_histories)
        evaluation_values = np.asarray(evaluation_histories)

        epochs = np.arange(training_values.shape[1])

        training_mean = np.mean(training_values, axis=0)
        training_std = np.std(training_values, axis=0, ddof=1)

        evaluation_mean = np.mean(evaluation_values, axis=0)
        evaluation_std = np.std(evaluation_values, axis=0, ddof=1)

        label = f"LR {rate:g}"
        color = palette[index % len(palette)]

        (training_line,) = axes[0].plot(
            epochs,
            training_mean,
            label=label,
            color=color,
            linewidth=2.6,
            zorder=3,
        )

        axes[0].fill_between(
            epochs,
            np.maximum(training_mean - training_std, 0),
            training_mean + training_std,
            color=training_line.get_color(),
            alpha=0.16,
            linewidth=0.8,
            edgecolor=training_line.get_color(),
            zorder=2,
        )

        (evaluation_line,) = axes[1].plot(
            epochs,
            evaluation_mean,
            label=label,
            color=color,
            linewidth=2.6,
            zorder=3,
        )

        axes[1].fill_between(
            epochs,
            np.maximum(evaluation_mean - evaluation_std, 0),
            evaluation_mean + evaluation_std,
            color=evaluation_line.get_color(),
            alpha=0.16,
            linewidth=0.8,
            edgecolor=evaluation_line.get_color(),
            zorder=2,
        )

    axes[0].set_title("Mean Training Loss")
    axes[1].set_title("Mean Evaluation Loss")

    # Display the early-training window without truncating the underlying data.
    max_epoch = int(max(axes[0].lines[0].get_xdata())) if axes[0].lines else 0
    x_right = 20 if max_epoch >= 20 else max_epoch

    for axis in axes:
        axis.set_xlim(left=0, right=x_right)
        axis.set_ylim(bottom=0)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Mean Squared Error (MSE)")
        axis.legend(title="Learning rate", frameon=True, fontsize=9)
        axis.grid(True, alpha=0.25, linewidth=0.8)
        axis.set_axisbelow(True)

    figure.suptitle(
        "Learning-Rate Robustness Across Multiple Seeds",
        fontsize=14,
        fontweight="bold",
    )

    figure.text(
        0.5,
        0.01,
        (
            "Early-training view (epochs 0–20 shown). "
            "Solid line = mean loss across seeds. "
            "Shaded area = ±1 sample standard deviation across seeds. "
            "Five random seeds. Full experiments ran for 100 epochs. "
            "Experimental 2–16–1 NumPy network "
            "(not the 11–16–4 agent-policy network)."
        ),
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#444444",
        wrap=True,
    )

    figure.tight_layout(rect=(0, 0.08, 1, 0.95))

    return figure
