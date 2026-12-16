import importlib

import numpy as np
import pytest

from arena.experiments.learning_rate_comparison import (
    LearningRateComparisonResult,
)
from arena.experiments.supervised_experiment import (
    SupervisedExperimentResult,
)


def create_result() -> LearningRateComparisonResult:
    """Create comparison data for visualization tests."""

    first = SupervisedExperimentResult(
        initial_training_loss=0.50,
        initial_evaluation_loss=0.60,
        final_training_loss=0.20,
        final_evaluation_loss=0.30,
        loss_history=[0.35, 0.20],
        evaluation_loss_history=[0.45, 0.30],
    )

    second = SupervisedExperimentResult(
        initial_training_loss=0.50,
        initial_evaluation_loss=0.60,
        final_training_loss=0.10,
        final_evaluation_loss=0.15,
        loss_history=[0.25, 0.10],
        evaluation_loss_history=[0.35, 0.15],
    )

    return LearningRateComparisonResult(
        experiments={
            0.01: first,
            0.1: second,
        }
    )


def get_plotting_module():
    """Load the plotting module using a non-interactive backend."""

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    return importlib.import_module(
        "arena.visualization.learning_rate_comparison"
    )


def test_plot_contains_training_and_evaluation_graphs() -> None:
    plotting = get_plotting_module()
    result = create_result()

    figure = plotting.plot_learning_rate_comparison(result)

    try:
        assert len(figure.axes) == 2

        assert figure.axes[0].get_title() == "Training Loss"
        assert figure.axes[1].get_title() == "Evaluation Loss"

        assert len(figure.axes[0].lines) == 2
        assert len(figure.axes[1].lines) == 2
    finally:
        figure.clear()


def test_plot_contains_correct_training_loss_data() -> None:
    plotting = get_plotting_module()
    result = create_result()

    figure = plotting.plot_learning_rate_comparison(result)

    try:
        axis = figure.axes[0]

        np.testing.assert_array_equal(
            axis.lines[0].get_xdata(),
            [0, 1, 2],
        )

        np.testing.assert_array_equal(
            axis.lines[0].get_ydata(),
            [0.50, 0.35, 0.20],
        )

        np.testing.assert_array_equal(
            axis.lines[1].get_ydata(),
            [0.50, 0.25, 0.10],
        )
    finally:
        figure.clear()


def test_plot_contains_correct_evaluation_loss_data() -> None:
    plotting = get_plotting_module()
    result = create_result()

    figure = plotting.plot_learning_rate_comparison(result)

    try:
        axis = figure.axes[1]

        np.testing.assert_array_equal(
            axis.lines[0].get_ydata(),
            [0.60, 0.45, 0.30],
        )

        np.testing.assert_array_equal(
            axis.lines[1].get_ydata(),
            [0.60, 0.35, 0.15],
        )
    finally:
        figure.clear()


def test_plot_has_correct_labels() -> None:
    plotting = get_plotting_module()
    result = create_result()

    figure = plotting.plot_learning_rate_comparison(result)

    try:
        assert figure._suptitle.get_text() == "Learning Rate Comparison"

        for axis in figure.axes:
            assert axis.get_xlabel() == "Epoch"
            assert axis.get_ylabel() == "Mean Squared Error (MSE)"

            legend_labels = [
                text.get_text()
                for text in axis.get_legend().get_texts()
            ]

            assert legend_labels == ["LR 0.01", "LR 0.1"]
    finally:
        figure.clear()


def test_plot_rejects_empty_experiments() -> None:
    plotting = get_plotting_module()

    result = LearningRateComparisonResult(experiments={})

    with pytest.raises(ValueError, match="At least one experiment"):
        plotting.plot_learning_rate_comparison(result)


def test_plot_rejects_unequal_histories() -> None:
    plotting = get_plotting_module()
    result = create_result()

    experiment = result.experiments[0.01]

    invalid_experiment = SupervisedExperimentResult(
        initial_training_loss=experiment.initial_training_loss,
        initial_evaluation_loss=experiment.initial_evaluation_loss,
        final_training_loss=experiment.final_training_loss,
        final_evaluation_loss=experiment.final_evaluation_loss,
        loss_history=[0.35, 0.20],
        evaluation_loss_history=[0.45],
    )

    result.experiments[0.01] = invalid_experiment

    with pytest.raises(ValueError, match="equal lengths"):
        plotting.plot_learning_rate_comparison(result)


def test_plot_rejects_empty_histories() -> None:
    plotting = get_plotting_module()

    experiment = SupervisedExperimentResult(
        initial_training_loss=0.50,
        initial_evaluation_loss=0.60,
        final_training_loss=0.50,
        final_evaluation_loss=0.60,
        loss_history=[],
        evaluation_loss_history=[],
    )

    result = LearningRateComparisonResult(
        experiments={0.01: experiment}
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        plotting.plot_learning_rate_comparison(result)