import numpy as np
import pytest

from arena.experiments.matched_policy_evaluation import (
    create_reference_scenario_bank,
    evaluate_matched_policies,
)
from arena.intelligence.checkpoint import save_q_learning_checkpoint
from arena.intelligence.genome import NeuralNetworkGenome
from arena.intelligence.network import FeedForwardNetwork
from arena.intelligence.reinforcement_learning import QLearning


def create_imitation_checkpoint(path) -> None:
    """Write a small valid imitation-policy checkpoint."""
    network = FeedForwardNetwork(
        input_size=11,
        hidden_size=16,
        output_size=4,
        seed=123,
    )
    genome = NeuralNetworkGenome.from_network(network)

    np.savez_compressed(
        path,
        input_size=np.array(11),
        hidden_size=np.array(16),
        output_size=np.array(4),
        parameters=genome.parameters,
    )


def create_q_learning_checkpoint(path, seed: int) -> None:
    """Write a valid Q-learning checkpoint with its training seed."""
    save_q_learning_checkpoint(
        learner=QLearning(seed=seed),
        path=path,
        metadata={"training_seed": seed},
    )


def create_checkpoints(tmp_path):
    imitation_path = tmp_path / "imitation.npz"
    create_imitation_checkpoint(imitation_path)

    q_paths = {}
    for seed in (42, 123):
        checkpoint_path = tmp_path / f"q_learning_{seed}.json"
        create_q_learning_checkpoint(checkpoint_path, seed)
        q_paths[seed] = checkpoint_path

    return imitation_path, q_paths


def run_small_evaluation(imitation_path, q_paths):
    return evaluate_matched_policies(
        imitation_checkpoint_path=imitation_path,
        q_learning_checkpoint_paths=q_paths,
        scenario_seeds=(31027,),
        episodes_per_seed=2,
        resources_per_episode=2,
        episode_steps=5,
    )


def test_reference_scenario_bank_is_reproducible_and_identified():
    first = create_reference_scenario_bank(
        scenario_seeds=(31027,),
        episodes_per_seed=2,
        resources_per_episode=2,
    )
    second = create_reference_scenario_bank(
        scenario_seeds=(31027,),
        episodes_per_seed=2,
        resources_per_episode=2,
    )

    assert [item.scenario_id for item in first] == [
        "31027:01",
        "31027:02",
    ]
    assert [item.fingerprint for item in first] == [
        item.fingerprint for item in second
    ]


def test_matched_evaluation_runs_all_policy_types(tmp_path):
    imitation_path, q_paths = create_checkpoints(tmp_path)

    report = run_small_evaluation(imitation_path, q_paths)

    assert report["configuration"]["scenario_count"] == 2
    assert set(report["policies"]) == {
        "rule_based",
        "imitation_xavier_seed_42",
        "q_learning_seed_42",
        "q_learning_seed_123",
    }

    for result in report["policies"].values():
        assert len(result["episodes"]) == 2
        assert result["summary"]["episode_count"] == 2
        assert len(result["paired_resource_differences_vs_rule_based"]) == 2


def test_every_policy_receives_identical_starting_scenarios(tmp_path):
    imitation_path, q_paths = create_checkpoints(tmp_path)

    report = run_small_evaluation(imitation_path, q_paths)
    fingerprints = {
        policy_id: [
            episode["scenario_fingerprint"]
            for episode in result["episodes"]
        ]
        for policy_id, result in report["policies"].items()
    }

    reference = fingerprints["rule_based"]

    assert all(values == reference for values in fingerprints.values())


def test_matched_evaluation_keeps_learned_policies_unchanged(tmp_path):
    imitation_path, q_paths = create_checkpoints(tmp_path)

    report = run_small_evaluation(imitation_path, q_paths)

    assert report["integrity"]["imitation_parameters_unchanged"] is True
    assert report["integrity"]["imitation_checkpoint_file_unchanged"] is True

    for checks in report["integrity"]["q_learning"].values():
        assert checks == {
            "q_table_unchanged": True,
            "learner_rng_unchanged": True,
            "checkpoint_file_unchanged": True,
        }

    assert report["q_learning_across_checkpoints"]["checkpoint_count"] == 2


def test_matched_evaluation_records_action_counts_and_checkpoint_hashes(
    tmp_path,
):
    imitation_path, q_paths = create_checkpoints(tmp_path)

    report = run_small_evaluation(imitation_path, q_paths)

    imitation_hash = report["checkpoint_manifest"][
        "imitation_xavier_seed_42"
    ]["sha256"]
    q_learning_hash = report["checkpoint_manifest"][
        "q_learning_seed_42"
    ]["sha256"]

    assert len(imitation_hash) == 64
    assert len(q_learning_hash) == 64

    for result in report["policies"].values():
        for episode in result["episodes"]:
            assert sum(episode["action_counts"].values()) == (
                episode["steps_completed"]
            )
            assert sum(episode["action_proportions"].values()) == pytest.approx(
                1.0
            )


def test_matched_evaluation_is_reproducible(tmp_path):
    imitation_path, q_paths = create_checkpoints(tmp_path)

    first = run_small_evaluation(imitation_path, q_paths)
    second = run_small_evaluation(imitation_path, q_paths)

    assert first["scenario_bank"] == second["scenario_bank"]
    assert first["policies"] == second["policies"]


def test_evaluation_does_not_mutate_the_shared_starting_scenario():
    from arena.experiments.matched_policy_evaluation import _evaluate_episode

    scenario = create_reference_scenario_bank(
        scenario_seeds=(31027,),
        episodes_per_seed=1,
        resources_per_episode=1,
    )[0]
    initial_agent_position = scenario.agents[0].position
    initial_resource_quantity = scenario.resources[0].quantity

    _evaluate_episode(
        scenario=scenario,
        genome=None,
        learner=None,
        episode_steps=5,
        fixed_delta_time=1.0 / 60.0,
    )

    assert scenario.agents[0].position == initial_agent_position
    assert scenario.resources[0].quantity == initial_resource_quantity


def test_matched_evaluation_rejects_missing_checkpoint(tmp_path):
    imitation_path, q_paths = create_checkpoints(tmp_path)
    q_paths[999] = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError, match="Q-learning checkpoint"):
        run_small_evaluation(imitation_path, q_paths)


def test_matched_evaluation_rejects_checkpoint_seed_mismatch(tmp_path):
    imitation_path, q_paths = create_checkpoints(tmp_path)

    with pytest.raises(ValueError, match="seed mismatch"):
        evaluate_matched_policies(
            imitation_checkpoint_path=imitation_path,
            q_learning_checkpoint_paths={999: q_paths[42]},
            scenario_seeds=(31027,),
            episodes_per_seed=1,
            episode_steps=1,
        )


def test_reference_scenario_bank_rejects_duplicate_seeds():
    with pytest.raises(ValueError, match="unique"):
        create_reference_scenario_bank(
            scenario_seeds=(31027, 31027),
        )
