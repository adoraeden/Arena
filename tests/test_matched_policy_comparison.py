
import numpy as np
import pytest

from arena.experiments.matched_policy_comparison import (
    _evaluate_comparison_episode,
    evaluate_all_policies,
)
from arena.experiments.matched_policy_evaluation import (
    create_reference_scenario_bank,
)
from arena.intelligence.checkpoint import save_q_learning_checkpoint
from arena.intelligence.dqn import DQNQNetwork
from arena.intelligence.dqn_checkpoint import save_dqn_checkpoint
from arena.intelligence.genome import NeuralNetworkGenome
from arena.intelligence.network import FeedForwardNetwork
from arena.intelligence.reinforcement_learning import QLearning


def create_imitation_checkpoint(path) -> None:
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


def create_dqn_checkpoint(path) -> None:
    network = DQNQNetwork(hidden_size=16, seed=42)

    save_dqn_checkpoint(
        network,
        path,
        metadata={"seed": 42},
    )


def create_q_learning_checkpoint(path, seed: int) -> None:
    save_q_learning_checkpoint(
        learner=QLearning(seed=seed),
        path=path,
        metadata={"training_seed": seed},
    )


def create_checkpoints(tmp_path):
    imitation_path = tmp_path / "imitation.npz"
    dqn_path = tmp_path / "dqn.npz"

    create_imitation_checkpoint(imitation_path)
    create_dqn_checkpoint(dqn_path)

    q_paths = {}
    for seed in (42, 123):
        checkpoint_path = tmp_path / f"q_learning_{seed}.json"
        create_q_learning_checkpoint(checkpoint_path, seed)
        q_paths[seed] = checkpoint_path

    return imitation_path, dqn_path, q_paths


def run_small_comparison(
    imitation_path,
    dqn_path,
    q_paths,
):
    return evaluate_all_policies(
        imitation_checkpoint_path=imitation_path,
        dqn_checkpoint_path=dqn_path,
        q_learning_checkpoint_paths=q_paths,
        scenario_seeds=(31027,),
        episodes_per_seed=2,
        resources_per_episode=2,
        episode_steps=5,
    )


def test_matched_comparison_runs_all_policy_types(tmp_path):
    imitation_path, dqn_path, q_paths = create_checkpoints(tmp_path)

    report = run_small_comparison(
        imitation_path,
        dqn_path,
        q_paths,
    )

    assert report["configuration"]["scenario_count"] == 2

    assert set(report["policies"]) == {
        "rule_based",
        "random",
        "imitation_seed_42",
        "dqn_seed_42",
        "q_learning_seed_42",
        "q_learning_seed_123",
    }

    for result in report["policies"].values():
        assert len(result["episodes"]) == 2
        assert result["summary"]["episode_count"] == 2


def test_every_policy_receives_identical_starting_scenarios(tmp_path):
    imitation_path, dqn_path, q_paths = create_checkpoints(tmp_path)

    report = run_small_comparison(
        imitation_path,
        dqn_path,
        q_paths,
    )

    fingerprints = {
        policy_id: [
            episode["scenario_fingerprint"]
            for episode in result["episodes"]
        ]
        for policy_id, result in report["policies"].items()
    }

    reference = fingerprints["rule_based"]

    assert all(
        values == reference
        for values in fingerprints.values()
    )


def test_matched_comparison_is_reproducible(tmp_path):
    imitation_path, dqn_path, q_paths = create_checkpoints(tmp_path)

    first = run_small_comparison(
        imitation_path,
        dqn_path,
        q_paths,
    )
    second = run_small_comparison(
        imitation_path,
        dqn_path,
        q_paths,
    )

    assert first["scenario_bank"] == second["scenario_bank"]
    assert first["policies"] == second["policies"]


def test_matched_comparison_keeps_learned_policies_unchanged(
    tmp_path,
):
    imitation_path, dqn_path, q_paths = create_checkpoints(tmp_path)

    report = run_small_comparison(
        imitation_path,
        dqn_path,
        q_paths,
    )

    integrity = report["integrity"]

    assert integrity["imitation_parameters_unchanged"] is True
    assert integrity["imitation_checkpoint_unchanged"] is True
    assert integrity["dqn_parameters_unchanged"] is True
    assert integrity["dqn_checkpoint_unchanged"] is True

    for checks in integrity["q_learning"].values():
        assert checks == {
            "q_table_unchanged": True,
            "rng_unchanged": True,
            "checkpoint_file_unchanged": True,
        }


def test_matched_comparison_records_checkpoint_hashes(tmp_path):
    imitation_path, dqn_path, q_paths = create_checkpoints(tmp_path)

    report = run_small_comparison(
        imitation_path,
        dqn_path,
        q_paths,
    )

    manifest = report["checkpoint_manifest"]

    for policy_id in (
        "imitation_seed_42",
        "dqn_seed_42",
        "q_learning_seed_42",
        "q_learning_seed_123",
    ):
        assert len(manifest[policy_id]["sha256"]) == 64


def test_matched_comparison_records_action_counts(tmp_path):
    imitation_path, dqn_path, q_paths = create_checkpoints(tmp_path)

    report = run_small_comparison(
        imitation_path,
        dqn_path,
        q_paths,
    )

    for result in report["policies"].values():
        for episode in result["episodes"]:
            assert sum(episode["action_counts"].values()) == (
                episode["steps_completed"]
            )

            assert sum(
                episode["action_proportions"].values()
            ) == pytest.approx(1.0)


def test_random_policy_evaluation_is_reproducible(tmp_path):
    imitation_path, dqn_path, q_paths = create_checkpoints(tmp_path)

    first = run_small_comparison(
        imitation_path,
        dqn_path,
        q_paths,
    )
    second = run_small_comparison(
        imitation_path,
        dqn_path,
        q_paths,
    )

    first_random = first["policies"]["random"]["episodes"]
    second_random = second["policies"]["random"]["episodes"]

    assert first_random == second_random


def test_comparison_records_evaluation_environment_difference(
    tmp_path,
):
    imitation_path, dqn_path, q_paths = create_checkpoints(tmp_path)

    report = run_small_comparison(
        imitation_path,
        dqn_path,
        q_paths,
    )

    configuration = report["configuration"]

    assert configuration["agents_per_episode"] == 1
    assert configuration["dqn_training_environment"] == (
        "two agents per episode"
    )
    assert "two agents" in configuration[
        "evaluation_environment_difference"
    ]


def test_evaluation_does_not_mutate_shared_starting_scenario():
    scenario = create_reference_scenario_bank(
        scenario_seeds=(31027,),
        episodes_per_seed=1,
        resources_per_episode=1,
    )[0]

    initial_agent_position = scenario.agents[0].position
    initial_resource_quantity = scenario.resources[0].quantity

    _evaluate_comparison_episode(
        scenario=scenario,
        policy_type="rule_based",
        genome=None,
        learner=None,
        dqn_network=None,
        episode_steps=5,
        fixed_delta_time=1.0 / 60.0,
    )

    assert scenario.agents[0].position == initial_agent_position
    assert scenario.resources[0].quantity == initial_resource_quantity


def test_comparison_rejects_missing_imitation_checkpoint(tmp_path):
    _, dqn_path, q_paths = create_checkpoints(tmp_path)

    with pytest.raises(FileNotFoundError, match="Imitation"):
        evaluate_all_policies(
            imitation_checkpoint_path=tmp_path / "missing_imitation.npz",
            dqn_checkpoint_path=dqn_path,
            q_learning_checkpoint_paths=q_paths,
            scenario_seeds=(31027,),
            episodes_per_seed=1,
            episode_steps=1,
        )


def test_comparison_rejects_missing_dqn_checkpoint(tmp_path):
    imitation_path, _, q_paths = create_checkpoints(tmp_path)

    with pytest.raises(FileNotFoundError, match="DQN"):
        evaluate_all_policies(
            imitation_checkpoint_path=imitation_path,
            dqn_checkpoint_path=tmp_path / "missing_dqn.npz",
            q_learning_checkpoint_paths=q_paths,
            scenario_seeds=(31027,),
            episodes_per_seed=1,
            episode_steps=1,
        )


def test_comparison_rejects_missing_q_learning_checkpoint(tmp_path):
    imitation_path, dqn_path, q_paths = create_checkpoints(tmp_path)
    q_paths[999] = tmp_path / "missing_q_learning.json"

    with pytest.raises(FileNotFoundError, match="Q-learning"):
        run_small_comparison(
            imitation_path,
            dqn_path,
            q_paths,
        )


def test_comparison_rejects_q_learning_checkpoint_seed_mismatch(
    tmp_path,
):
    imitation_path, dqn_path, q_paths = create_checkpoints(tmp_path)

    with pytest.raises(ValueError, match="seed mismatch"):
        evaluate_all_policies(
            imitation_checkpoint_path=imitation_path,
            dqn_checkpoint_path=dqn_path,
            q_learning_checkpoint_paths={999: q_paths[42]},
            scenario_seeds=(31027,),
            episodes_per_seed=1,
            episode_steps=1,
        )


def test_comparison_requires_at_least_one_q_learning_checkpoint(
    tmp_path,
):
    imitation_path, dqn_path, _ = create_checkpoints(tmp_path)

    with pytest.raises(ValueError, match="At least one"):
        evaluate_all_policies(
            imitation_checkpoint_path=imitation_path,
            dqn_checkpoint_path=dqn_path,
            q_learning_checkpoint_paths={},
            scenario_seeds=(31027,),
            episodes_per_seed=1,
            episode_steps=1,
        )
