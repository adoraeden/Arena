
import numpy as np
import pytest

from arena.experiments.imitation_policy_evaluation import (
    evaluate_imitation_policy,
    load_imitation_genome,
)
from arena.intelligence.genome import NeuralNetworkGenome
from arena.intelligence.network import FeedForwardNetwork


def create_checkpoint(
    path,
    architecture: tuple[int, int, int] = (11, 16, 4),
) -> None:
    """Create a temporary checkpoint for evaluation tests."""
    input_size, hidden_size, output_size = architecture

    network = FeedForwardNetwork(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=output_size,
        seed=42,
    )

    genome = NeuralNetworkGenome.from_network(network)

    np.savez_compressed(
        path,
        input_size=np.array(input_size),
        hidden_size=np.array(hidden_size),
        output_size=np.array(output_size),
        parameters=genome.parameters,
    )


def test_load_imitation_genome_from_checkpoint(tmp_path):
    checkpoint_path = tmp_path / "policy.npz"
    create_checkpoint(checkpoint_path)

    genome = load_imitation_genome(checkpoint_path)

    assert genome.input_size == 11
    assert genome.hidden_size == 16
    assert genome.output_size == 4
    assert genome.parameters.size == 260


def test_load_imitation_genome_rejects_missing_checkpoint(tmp_path):
    checkpoint_path = tmp_path / "missing.npz"

    with pytest.raises(FileNotFoundError):
        load_imitation_genome(checkpoint_path)


def test_load_imitation_genome_rejects_wrong_architecture(tmp_path):
    checkpoint_path = tmp_path / "wrong_architecture.npz"
    create_checkpoint(
        checkpoint_path,
        architecture=(10, 16, 4),
    )

    with pytest.raises(ValueError, match="Expected architecture"):
        load_imitation_genome(checkpoint_path)


def test_evaluation_runs_both_policies(tmp_path):
    checkpoint_path = tmp_path / "policy.npz"
    create_checkpoint(checkpoint_path)

    report = evaluate_imitation_policy(
        checkpoint_path=checkpoint_path,
        episode_count=2,
        agents_per_episode=2,
        resources_per_episode=1,
        episode_duration=0.2,
        fixed_delta_time=1.0 / 60.0,
        seed=42,
    )

    assert report["architecture"] == [11, 16, 4]

    assert len(report["rule_based"]["episodes"]) == 2
    assert len(report["imitation_neural"]["episodes"]) == 2

    for policy_name in ("rule_based", "imitation_neural"):
        summary = report[policy_name]["summary"]

        assert summary["episode_count"] == 2
        assert summary["agents_per_episode"] == 2
        assert 0 <= summary["average_survival_rate"] <= 1
        assert summary["average_survivors"] <= 2
        assert np.isfinite(summary["average_fitness"])


def test_evaluation_is_reproducible_with_same_seed(tmp_path):
    checkpoint_path = tmp_path / "policy.npz"
    create_checkpoint(checkpoint_path)

    configuration = {
        "checkpoint_path": checkpoint_path,
        "episode_count": 2,
        "agents_per_episode": 2,
        "resources_per_episode": 1,
        "episode_duration": 0.2,
        "fixed_delta_time": 1.0 / 60.0,
        "seed": 42,
    }

    first = evaluate_imitation_policy(**configuration)
    second = evaluate_imitation_policy(**configuration)

    assert (
        first["rule_based"]["episodes"]
        == second["rule_based"]["episodes"]
    )

    assert (
        first["imitation_neural"]["episodes"]
        == second["imitation_neural"]["episodes"]
    )
