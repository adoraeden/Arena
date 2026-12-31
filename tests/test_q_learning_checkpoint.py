import json

import pytest

from arena.agents.decision import DecisionType
from arena.intelligence.checkpoint import (
    load_q_learning_checkpoint,
    save_q_learning_checkpoint,
)
from arena.intelligence.reinforcement_learning import (
    EnergyLevel,
    QLearning,
    QTable,
    ResourceProximity,
    RLState,
)


def test_checkpoint_restores_q_table_and_configuration(tmp_path):
    state = RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.NEARBY,
        nearby_agent=False,
        boundary_danger=False,
    )

    q_table = QTable(initial_value=0.25)
    q_table.set_value(state, DecisionType.SEEK_RESOURCE, 5.5)
    q_table.set_value(state, DecisionType.IDLE, 2.0)

    learner = QLearning(
        learning_rate=0.2,
        discount_factor=0.95,
        q_table=q_table,
        seed=42,
    )

    metadata = {
        "training_seed": 42,
        "episodes_completed": 100,
    }

    checkpoint_path = tmp_path / "q_learning_checkpoint.json"

    save_q_learning_checkpoint(
        learner=learner,
        path=checkpoint_path,
        metadata=metadata,
    )

    restored = load_q_learning_checkpoint(checkpoint_path)

    assert restored.learner.learning_rate == 0.2
    assert restored.learner.discount_factor == 0.95

    assert (
        restored.learner.q_table.initial_value
        == 0.25
    )

    assert (
        restored.learner.q_table.get_values(state)
        == learner.q_table.get_values(state)
    )

    assert restored.metadata == metadata


def create_checkpoint_file(tmp_path):
    """Create a small checkpoint for validation tests."""
    state = RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.NEARBY,
        nearby_agent=False,
        boundary_danger=False,
    )

    learner = QLearning(seed=42)
    learner.q_table.set_value(
        state,
        DecisionType.SEEK_RESOURCE,
        5.5,
    )

    checkpoint_path = tmp_path / "test_checkpoint.json"

    save_q_learning_checkpoint(
        learner=learner,
        path=checkpoint_path,
        metadata={"training_seed": 42},
    )

    return checkpoint_path


def test_checkpoint_rejects_invalid_format(tmp_path):
    checkpoint_path = create_checkpoint_file(tmp_path)

    data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    data["format"] = "invalid_format"

    checkpoint_path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_q_learning_checkpoint(checkpoint_path)


def test_checkpoint_rejects_unsupported_version(tmp_path):
    checkpoint_path = create_checkpoint_file(tmp_path)

    data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    data["version"] = 999

    checkpoint_path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_q_learning_checkpoint(checkpoint_path)


def test_checkpoint_rejects_corrupted_json(tmp_path):
    checkpoint_path = tmp_path / "corrupted.json"
    checkpoint_path.write_text(
        "{ this is not valid JSON",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_q_learning_checkpoint(checkpoint_path)


def test_checkpoint_rejects_non_finite_q_values(tmp_path):
    checkpoint_path = create_checkpoint_file(tmp_path)

    data = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    data["q_table"]["entries"][0]["action_values"][
        DecisionType.SEEK_RESOURCE.value
    ] = float("nan")

    checkpoint_path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_q_learning_checkpoint(checkpoint_path)


def test_checkpoint_rejects_unknown_energy_level(tmp_path):
    checkpoint_path = create_checkpoint_file(tmp_path)

    data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    data["q_table"]["entries"][0]["state"]["energy"] = "extreme"

    checkpoint_path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_q_learning_checkpoint(checkpoint_path)
