
import numpy as np

from arena.intelligence.dqn import DQNQNetwork
from arena.intelligence.dqn_checkpoint import (
    load_dqn_checkpoint,
    save_dqn_checkpoint,
)


def test_dqn_checkpoint_preserves_network_predictions(tmp_path):
    network = DQNQNetwork(hidden_size=16, seed=42)
    inputs = np.array(
        [1, 0, 0, 0, 1, 0, 0, 1],
        dtype=np.float32,
    )

    original_predictions = network.forward(inputs)

    checkpoint_path = tmp_path / "dqn_checkpoint.npz"

    save_dqn_checkpoint(
        network,
        checkpoint_path,
        metadata={"seed": 42},
    )

    loaded = load_dqn_checkpoint(checkpoint_path)
    restored_predictions = loaded.network.forward(inputs)

    np.testing.assert_allclose(
        original_predictions,
        restored_predictions,
    )

    assert loaded.metadata["seed"] == 42


def test_dqn_checkpoint_preserves_network_parameters(tmp_path):
    network = DQNQNetwork(hidden_size=16, seed=42)
    checkpoint_path = tmp_path / "dqn_checkpoint.npz"

    save_dqn_checkpoint(network, checkpoint_path)
    loaded = load_dqn_checkpoint(checkpoint_path)

    for name in (
        "weights_input_hidden",
        "bias_hidden",
        "weights_hidden_output",
        "bias_output",
    ):
        np.testing.assert_array_equal(
            getattr(network, name),
            getattr(loaded.network, name),
        )
