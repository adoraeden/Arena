
import importlib

import numpy as np
import pytest

from arena.experiments.supervised_experiment import (
    SupervisedExperimentResult,
)


def create_result() -> SupervisedExperimentResult:
    """Create a small experiment result for plotting tests."""
    return SupervisedExperimentResult(
        initial_training_loss=0.40,
        initial_evaluation_loss=0.50,
        final_training_loss=0.10,
        final_evaluation_loss=0.15,
        loss_history=[0.25, 0.18, 0.10],
        evaluation_loss_history=[0.35, 0.24, 0.15],
    )


def get_plotting_module():
    """Load the plotting module using a non-interactive backend."""

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    return importlib.import_module(
        "arena.visualization.learning_curves"
    )

def test_plot_contains_training_and_evaluation_curves() -> None:
    plotting = get_plotting_module()
    result = create_result()

    figure = plotting.plot_learning_curves(result)

    try:
        axis = figure.axes[0]

        assert len(axis.lines) == 2

        np.testing.assert_array_equal(
            axis.lines[0].get_xdata(),
            [0, 1, 2, 3],
        )

        np.testing.assert_array_equal(
            axis.lines[0].get_ydata(),
            [0.40, 0.25, 0.18, 0.10],
        )

        np.testing.assert_array_equal(
            axis.lines[1].get_ydata(),
            [0.50, 0.35, 0.24, 0.15],
        )
    finally:
        figure.clear()


def test_plot_has_correct_labels() -> None:
    plotting = get_plotting_module()
    result = create_result()

    figure = plotting.plot_learning_curves(result)

    try:
        axis = figure.axes[0]

        assert axis.get_xlabel() == "Epoch"
        assert axis.get_ylabel() == "Mean Squared Error (MSE)"
        assert axis.get_title() == "Training and Evaluation Loss"

        legend_labels = [
            text.get_text()
            for text in axis.get_legend().get_texts()
        ]

        assert legend_labels == [
            "Training loss",
            "Evaluation loss",
        ]
    finally:
        figure.clear()


def test_plot_rejects_unequal_histories() -> None:
    plotting = get_plotting_module()
    result = create_result()

    result = SupervisedExperimentResult(
        initial_training_loss=result.initial_training_loss,
        initial_evaluation_loss=result.initial_evaluation_loss,
        final_training_loss=result.final_training_loss,
        final_evaluation_loss=result.final_evaluation_loss,
        loss_history=[0.25, 0.18],
        evaluation_loss_history=[0.35],
    )

    with pytest.raises(ValueError, match="equal lengths"):
        plotting.plot_learning_curves(result)


def test_plot_rejects_empty_histories() -> None:
    plotting = get_plotting_module()
    result = SupervisedExperimentResult(
        initial_training_loss=0.40,
        initial_evaluation_loss=0.50,
        final_training_loss=0.40,
        final_evaluation_loss=0.50,
        loss_history=[],
        evaluation_loss_history=[],
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        plotting.plot_learning_curves(result)
