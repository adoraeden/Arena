
import importlib

import numpy as np
import pytest

from arena.experiments.learning_rate_comparison import (
    LearningRateComparisonResult,
)
from arena.experiments.learning_rate_robustness import (
    LearningRateRobustnessResult,
)
from arena.experiments.supervised_experiment import (
    SupervisedExperimentResult,
)


def create_experiment(
    initial_training: float,
    initial_evaluation: float,
    training_history: list[float],
    evaluation_history: list[float],
) -> SupervisedExperimentResult:
    """Create an experiment result for visualization tests."""

    return SupervisedExperimentResult(
        initial_training_loss=initial_training,
        initial_evaluation_loss=initial_evaluation,
        final_training_loss=training_history[-1],
        final_evaluation_loss=evaluation_history[-1],
        loss_history=training_history,
        evaluation_loss_history=evaluation_history,
    )


def create_result() -> LearningRateRobustnessResult:
    """Create known results from two seeds and two learning rates."""

    seed_42 = LearningRateComparisonResult(
        experiments={
            0.01: create_experiment(
                0.5, 0.6, [0.3, 0.1], [0.4, 0.2]
            ),
            0.1: create_experiment(
                0.5, 0.6, [0.2, 0.1], [0.3, 0.1]
            ),
        }
    )

    seed_123 = LearningRateComparisonResult(
        experiments={
            0.01: create_experiment(
                0.7, 0.8, [0.5, 0.3], [0.6, 0.4]
            ),
            0.1: create_experiment(
                0.7, 0.8, [0.4, 0.3], [0.5, 0.3]
            ),
        }
    )

    return LearningRateRobustnessResult(
        experiments_by_seed={
            42: seed_42,
            123: seed_123,
        },
        summary_by_learning_rate={},
    )


def get_plotting_module():
    """Load the plotting module using a non-interactive backend."""

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    return importlib.import_module(
        "arena.visualization.learning_rate_robustness"
    )


def test_plot_contains_training_and_evaluation_graphs() -> None:
    plotting = get_plotting_module()

    figure = plotting.plot_learning_rate_robustness(create_result())

    try:
        assert len(figure.axes) == 2

        assert figure.axes[0].get_title() == "Mean Training Loss"
        assert figure.axes[1].get_title() == "Mean Evaluation Loss"

        for axis in figure.axes:
            assert len(axis.lines) == 2
            assert len(axis.collections) == 2
    finally:
        figure.clear()


def test_plot_calculates_mean_training_curves() -> None:
    plotting = get_plotting_module()

    figure = plotting.plot_learning_rate_robustness(create_result())

    try:
        training_axis = figure.axes[0]

        np.testing.assert_allclose(
            training_axis.lines[0].get_ydata(),
            [0.6, 0.4, 0.2],
        )

        np.testing.assert_allclose(
            training_axis.lines[1].get_ydata(),
            [0.6, 0.3, 0.2],
        )

        np.testing.assert_array_equal(
            training_axis.lines[0].get_xdata(),
            [0, 1, 2],
        )
    finally:
        figure.clear()


def test_plot_calculates_mean_evaluation_curves() -> None:
    plotting = get_plotting_module()

    figure = plotting.plot_learning_rate_robustness(create_result())

    try:
        evaluation_axis = figure.axes[1]

        np.testing.assert_allclose(
            evaluation_axis.lines[0].get_ydata(),
            [0.7, 0.5, 0.3],
        )

        np.testing.assert_allclose(
            evaluation_axis.lines[1].get_ydata(),
            [0.7, 0.4, 0.2],
        )
    finally:
        figure.clear()


def test_plot_shaded_regions_show_standard_deviation() -> None:
    plotting = get_plotting_module()

    figure = plotting.plot_learning_rate_robustness(create_result())

    try:
        collection = figure.axes[0].collections[0]
        vertices = collection.get_paths()[0].vertices

        expected_mean = np.array([0.6, 0.4, 0.2])
        expected_std = np.sqrt(0.02)

        for epoch, mean, std in zip(
            range(3),
            expected_mean,
            np.full(3, expected_std),
            strict=True,
        ):
            values = vertices[
                np.isclose(vertices[:, 0], epoch),
                1,
            ]

            assert np.min(values) == pytest.approx(mean - std)
            assert np.max(values) == pytest.approx(mean + std)
    finally:
        figure.clear()


def test_plot_has_correct_labels() -> None:
    plotting = get_plotting_module()

    figure = plotting.plot_learning_rate_robustness(create_result())

    try:
        assert figure._suptitle.get_text() == (
            "Learning-Rate Robustness Across Multiple Seeds"
        )

        for axis in figure.axes:
            assert axis.get_xlabel() == "Epoch"
            assert axis.get_ylabel() ==  "Mean Squared Error (MSE)"

            labels = [
                text.get_text()
                for text in axis.get_legend().get_texts()
            ]

            assert labels == ["LR 0.01", "LR 0.1"]
    finally:
        figure.clear()


def test_plot_rejects_empty_experiments() -> None:
    plotting = get_plotting_module()

    result = LearningRateRobustnessResult(
        experiments_by_seed={},
        summary_by_learning_rate={},
    )

    with pytest.raises(ValueError, match="At least one seed"):
        plotting.plot_learning_rate_robustness(result)


def test_plot_rejects_only_one_seed() -> None:
    plotting = get_plotting_module()
    result = create_result()

    result.experiments_by_seed.pop(123)

    with pytest.raises(ValueError, match="At least two"):
        plotting.plot_learning_rate_robustness(result)


def test_plot_rejects_different_learning_rates() -> None:
    plotting = get_plotting_module()
    result = create_result()

    result.experiments_by_seed[123].experiments.pop(0.1)

    with pytest.raises(ValueError, match="same learning rates"):
        plotting.plot_learning_rate_robustness(result)


def test_plot_rejects_unequal_histories() -> None:
    plotting = get_plotting_module()
    result = create_result()

    result.experiments_by_seed[42].experiments[0.01] = (
        create_experiment(
            0.5, 0.6, [0.3, 0.1], [0.4]
        )
    )

    with pytest.raises(ValueError, match="equal lengths"):
        plotting.plot_learning_rate_robustness(result)


def test_plot_rejects_different_epoch_counts_across_seeds() -> None:
    plotting = get_plotting_module()
    result = create_result()

    result.experiments_by_seed[123].experiments[0.01] = (
        create_experiment(
            0.7, 0.8, [0.5, 0.4, 0.3], [0.6, 0.5, 0.4]
        )
    )

    with pytest.raises(ValueError, match="equal history lengths"):
        plotting.plot_learning_rate_robustness(result)


def test_plot_rejects_empty_histories() -> None:
    plotting = get_plotting_module()
    result = create_result()

    result.experiments_by_seed[42].experiments[0.01] = (
        SupervisedExperimentResult(
            initial_training_loss=0.5,
            initial_evaluation_loss=0.6,
            final_training_loss=0.5,
            final_evaluation_loss=0.6,
            loss_history=[],
            evaluation_loss_history=[],
        )
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        plotting.plot_learning_rate_robustness(result)
