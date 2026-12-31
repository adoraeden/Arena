
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arena.agents.decision import DecisionType
from arena.intelligence.reinforcement_learning import (
    EnergyLevel,
    QLearning,
    QTable,
    ResourceProximity,
    RLState,
)

CHECKPOINT_FORMAT = "arena_q_learning"
CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class LoadedQLearningCheckpoint:
    """Store a restored Q-learning agent and its experiment metadata."""

    learner: QLearning
    metadata: dict[str, Any]


def save_q_learning_checkpoint(
    learner: QLearning,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save a Q-learning agent's configuration and Q-table."""

    if not isinstance(learner, QLearning):
        raise ValueError("Learner must be a QLearning instance.")

    if metadata is None:
        metadata = {}

    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a dictionary.")

    path = Path(path)

    entries = []

    for state, action_values in learner.q_table.get_entries().items():
        entries.append({
            "state": {
                "energy": state.energy.value,
                "resource": state.resource.value,
                "nearby_agent": state.nearby_agent,
                "boundary_danger": state.boundary_danger,
            },
            "action_values": {
                action.value: value
                for action, value in action_values.items()
            },
        })

    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "learner": {
            "learning_rate": learner.learning_rate,
            "discount_factor": learner.discount_factor,
            "seed": learner.seed,
        },
        "q_table": {
            "initial_value": learner.q_table.initial_value,
            "entries": entries,
        },
        "metadata": metadata,
    }

    try:
        content = json.dumps(
            checkpoint,
            indent=4,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Checkpoint contains invalid JSON data.") from error

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")

    try:
        temporary_path.write_text(content, encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_q_learning_checkpoint(
    path: str | Path,
) -> LoadedQLearningCheckpoint:
    """Load a Q-learning agent and its Q-table from a checkpoint."""

    path = Path(path)

    try:
        checkpoint = json.loads(path.read_text(encoding="utf-8"))

        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must contain a JSON object.")

        if checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("Invalid Q-learning checkpoint format.")

        if checkpoint.get("version") != CHECKPOINT_VERSION:
            raise ValueError("Unsupported checkpoint version.")

        learner_data = checkpoint["learner"]
        table_data = checkpoint["q_table"]
        metadata = checkpoint["metadata"]

        if not isinstance(learner_data, dict):
            raise ValueError("Invalid learner configuration.")

        if not isinstance(table_data, dict):
            raise ValueError("Invalid Q-table data.")

        if not isinstance(metadata, dict):
            raise ValueError("Invalid checkpoint metadata.")

        q_table = QTable(
            initial_value=table_data["initial_value"]
        )

        if not isinstance(table_data["entries"], list):
            raise ValueError("Q-table entries must be a list.")

        for entry in table_data["entries"]:
            state_data = entry["state"]
            action_values = entry["action_values"]

            if not isinstance(state_data, dict):
                raise ValueError("Invalid state data.")

            if not isinstance(action_values, dict):
                raise ValueError("Invalid action values.")

            nearby_agent = state_data["nearby_agent"]
            boundary_danger = state_data["boundary_danger"]

            if type(nearby_agent) is not bool:
                raise ValueError("Nearby-agent state must be boolean.")

            if type(boundary_danger) is not bool:
                raise ValueError("Boundary-danger state must be boolean.")

            state = RLState(
                energy=EnergyLevel(state_data["energy"]),
                resource=ResourceProximity(state_data["resource"]),
                nearby_agent=nearby_agent,
                boundary_danger=boundary_danger,
            )

            for action_name, value in action_values.items():
                action = DecisionType(action_name)
                q_table.set_value(state, action, value)

        learner = QLearning(
            learning_rate=learner_data["learning_rate"],
            discount_factor=learner_data["discount_factor"],
            q_table=q_table,
            seed=learner_data["seed"],
        )

        return LoadedQLearningCheckpoint(
            learner=learner,
            metadata=metadata,
        )

    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError("Invalid Q-learning checkpoint contents.") from error
