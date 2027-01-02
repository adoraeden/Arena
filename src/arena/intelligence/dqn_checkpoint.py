
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from arena.intelligence.dqn import DQNQNetwork

CHECKPOINT_FORMAT = "arena_dqn"
CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class LoadedDQNCheckpoint:
    """Store a restored DQN network and experiment metadata."""

    network: DQNQNetwork
    metadata: dict[str, Any]


def save_dqn_checkpoint(
    network: DQNQNetwork,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save DQN network parameters and experiment metadata."""

    if not isinstance(network, DQNQNetwork):
        raise ValueError("network must be a DQNQNetwork")

    if metadata is None:
        metadata = {}

    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a dictionary")

    try:
        metadata_json = json.dumps(
            metadata,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Metadata must contain valid JSON data") from error

    parameters = {
        "weights_input_hidden": network.weights_input_hidden,
        "bias_hidden": network.bias_hidden,
        "weights_hidden_output": network.weights_hidden_output,
        "bias_output": network.bias_output,
    }

    if not all(
        np.all(np.isfinite(parameter))
        for parameter in parameters.values()
    ):
        raise ValueError("Network parameters must be finite")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")

    try:
        with temporary_path.open("wb") as file:
            np.savez_compressed(
                file,
                format=np.array(CHECKPOINT_FORMAT),
                version=np.array(CHECKPOINT_VERSION),
                hidden_size=np.array(network.hidden_size),
                metadata=np.array(metadata_json),
                **parameters,
            )

        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_dqn_checkpoint(
    path: str | Path,
) -> LoadedDQNCheckpoint:
    """Restore a DQN network from a saved checkpoint."""

    path = Path(path)

    try:
        with np.load(path, allow_pickle=False) as checkpoint:
            if str(checkpoint["format"].item()) != CHECKPOINT_FORMAT:
                raise ValueError("Invalid DQN checkpoint format")

            if int(checkpoint["version"].item()) != CHECKPOINT_VERSION:
                raise ValueError("Unsupported DQN checkpoint version")

            hidden_size = int(checkpoint["hidden_size"].item())

            metadata = json.loads(
                str(checkpoint["metadata"].item())
            )

            if not isinstance(metadata, dict):
                raise ValueError("Invalid checkpoint metadata")

            network = DQNQNetwork(hidden_size=hidden_size)

            expected_shapes = {
                "weights_input_hidden": (
                    hidden_size,
                    DQNQNetwork.INPUT_SIZE,
                ),
                "bias_hidden": (hidden_size,),
                "weights_hidden_output": (
                    DQNQNetwork.OUTPUT_SIZE,
                    hidden_size,
                ),
                "bias_output": (DQNQNetwork.OUTPUT_SIZE,),
            }

            for name, expected_shape in expected_shapes.items():
                parameter = np.asarray(
                    checkpoint[name],
                    dtype=np.float64,
                )

                if parameter.shape != expected_shape:
                    raise ValueError(
                        f"Invalid shape for {name}: "
                        f"expected {expected_shape}, got {parameter.shape}"
                    )

                if not np.all(np.isfinite(parameter)):
                    raise ValueError(
                        f"{name} contains non-finite values"
                    )

                getattr(network, name)[:] = parameter

            return LoadedDQNCheckpoint(
                network=network,
                metadata=metadata,
            )

    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "Invalid or unreadable DQN checkpoint"
        ) from error
