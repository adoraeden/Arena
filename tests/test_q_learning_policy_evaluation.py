
import pytest

from arena.experiments.q_learning_policy_evaluation import (
    evaluate_q_learning_policy,
)
from arena.intelligence.checkpoint import save_q_learning_checkpoint
from arena.intelligence.reinforcement_learning import QLearning


def create_test_checkpoint(tmp_path):
    """Save a small Q-learning checkpoint for evaluation tests."""
    learner = QLearning(seed=42)
    checkpoint_path = tmp_path / "test_q_learning.json"

    save_q_learning_checkpoint(
        learner=learner,
        path=checkpoint_path,
        metadata={
            "training_seed": 42,
            "episodes_completed": 100,
        },
    )

    return checkpoint_path


def test_frozen_evaluation_runs_multiple_episodes(tmp_path):
    checkpoint_path = create_test_checkpoint(tmp_path)

    report = evaluate_q_learning_policy(
        checkpoint_path=checkpoint_path,
        episode_count=2,
        agents_per_episode=1,
        resources_per_episode=1,
        episode_steps=5,
        seed=2027,
    )

    assert len(report["episodes"]) == 2
    assert report["training_seed"] == 42
    assert report["summary"]["episode_count"] == 2


def test_frozen_evaluation_does_not_modify_q_table(tmp_path):
    checkpoint_path = create_test_checkpoint(tmp_path)

    report = evaluate_q_learning_policy(
        checkpoint_path=checkpoint_path,
        episode_count=2,
        agents_per_episode=1,
        resources_per_episode=1,
        episode_steps=5,
        seed=2027,
    )

    assert report["integrity"]["q_table_unchanged"] is True
    assert report["q_table"]["stored_states_before_evaluation"] == 0


def test_frozen_evaluation_does_not_consume_learner_rng(tmp_path):
    checkpoint_path = create_test_checkpoint(tmp_path)

    report = evaluate_q_learning_policy(
        checkpoint_path=checkpoint_path,
        episode_count=2,
        agents_per_episode=1,
        resources_per_episode=1,
        episode_steps=5,
        seed=2027,
    )

    assert report["integrity"]["learner_rng_unchanged"] is True


def test_frozen_evaluation_records_action_counts(tmp_path):
    checkpoint_path = create_test_checkpoint(tmp_path)

    report = evaluate_q_learning_policy(
        checkpoint_path=checkpoint_path,
        episode_count=2,
        agents_per_episode=1,
        resources_per_episode=1,
        episode_steps=5,
        seed=2027,
    )

    for episode in report["episodes"]:
        assert sum(episode["action_counts"].values()) == (
            episode["steps_completed"]
        )


def test_frozen_evaluation_is_reproducible(tmp_path):
    checkpoint_path = create_test_checkpoint(tmp_path)

    configuration = {
        "checkpoint_path": checkpoint_path,
        "episode_count": 2,
        "agents_per_episode": 1,
        "resources_per_episode": 1,
        "episode_steps": 5,
        "seed": 2027,
    }

    first = evaluate_q_learning_policy(**configuration)
    second = evaluate_q_learning_policy(**configuration)

    assert first["episodes"] == second["episodes"]


def test_frozen_evaluation_rejects_zero_episodes(tmp_path):
    checkpoint_path = create_test_checkpoint(tmp_path)

    with pytest.raises(ValueError):
        evaluate_q_learning_policy(
            checkpoint_path=checkpoint_path,
            episode_count=0,
        )


def test_frozen_evaluation_rejects_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate_q_learning_policy(
            checkpoint_path=tmp_path / "missing.json",
        )
