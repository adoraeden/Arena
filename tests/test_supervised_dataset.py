
import numpy as np
import pytest

from arena.experiments.supervised_dataset import (
    generate_supervised_dataset,
)


def test_dataset_has_requested_sizes_and_shapes() -> None:
    dataset = generate_supervised_dataset(
        training_size=100,
        evaluation_size=25,
    )

    assert dataset.training_inputs.shape == (100, 2)
    assert dataset.training_targets.shape == (100, 1)

    assert dataset.evaluation_inputs.shape == (25, 2)
    assert dataset.evaluation_targets.shape == (25, 1)


def test_dataset_inputs_are_within_expected_range() -> None:
    dataset = generate_supervised_dataset(seed=42)

    assert np.all(dataset.training_inputs >= -1.0)
    assert np.all(dataset.training_inputs <= 1.0)

    assert np.all(dataset.evaluation_inputs >= -1.0)
    assert np.all(dataset.evaluation_inputs <= 1.0)


def test_dataset_targets_match_known_relationship() -> None:
    dataset = generate_supervised_dataset(seed=42)

    for inputs, targets in (
        (dataset.training_inputs, dataset.training_targets),
        (dataset.evaluation_inputs, dataset.evaluation_targets),
    ):
        expected_targets = np.tanh(
            np.tanh(
                0.8 * inputs[:, 0:1] - 0.4 * inputs[:, 1:2]
            ) + 0.2
        )

        assert np.allclose(targets, expected_targets)


def test_dataset_is_reproducible_with_same_seed() -> None:
    first = generate_supervised_dataset(seed=42)
    second = generate_supervised_dataset(seed=42)

    assert np.array_equal(
        first.training_inputs,
        second.training_inputs,
    )
    assert np.array_equal(
        first.training_targets,
        second.training_targets,
    )
    assert np.array_equal(
        first.evaluation_inputs,
        second.evaluation_inputs,
    )
    assert np.array_equal(
        first.evaluation_targets,
        second.evaluation_targets,
    )

def test_dataset_changes_with_different_seeds() -> None:
    first = generate_supervised_dataset(seed=42)
    second = generate_supervised_dataset(seed=123)

    assert not np.array_equal(
        first.training_inputs,
        second.training_inputs,
    )

    assert not np.array_equal(
        first.evaluation_inputs,
        second.evaluation_inputs,
    )


def test_training_and_evaluation_inputs_are_separate() -> None:
    dataset = generate_supervised_dataset(seed=42)

    assert not np.shares_memory(
        dataset.training_inputs,
        dataset.evaluation_inputs,
    )

    assert not np.array_equal(
        dataset.training_inputs,
        dataset.evaluation_inputs,
    )


@pytest.mark.parametrize("size", [0, -1, -10])
def test_dataset_rejects_non_positive_training_size(
    size: int,
) -> None:
    with pytest.raises(ValueError, match="Training size"):
        generate_supervised_dataset(training_size=size)


@pytest.mark.parametrize("size", [0, -1, -10])
def test_dataset_rejects_non_positive_evaluation_size(
    size: int,
) -> None:
    with pytest.raises(ValueError, match="Evaluation size"):
        generate_supervised_dataset(evaluation_size=size)


@pytest.mark.parametrize("size", [1.5, True, "100"])
def test_dataset_rejects_invalid_training_size(
    size: object,
) -> None:
    with pytest.raises(ValueError, match="Training size"):
        generate_supervised_dataset(training_size=size)


@pytest.mark.parametrize("size", [1.5, True, "25"])
def test_dataset_rejects_invalid_evaluation_size(
    size: object,
) -> None:
    with pytest.raises(ValueError, match="Evaluation size"):
        generate_supervised_dataset(evaluation_size=size)
