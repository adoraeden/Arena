
import numpy as np
import pytest

from arena.agents.decision import DecisionType
from arena.intelligence.backpropagation import calculate_dqn_gradients
from arena.intelligence.dqn import (
    DQNLossCalculator,
    DQNQNetwork,
    DQNStateEncoder,
    DQNTargetCalculator,
    DQNTrainer,
    ReplayBuffer,
)
from arena.intelligence.reinforcement_learning import (
    EnergyLevel,
    Experience,
    ResourceProximity,
    RLState,
)


def make_rl_state(
    energy=EnergyLevel.HIGH,
    resource=ResourceProximity.NEARBY,
    nearby_agent=False,
    boundary_danger=False,
):
    return RLState(
        energy=energy,
        resource=resource,
        nearby_agent=nearby_agent,
        boundary_danger=boundary_danger,
    )


def test_encode_returns_eight_features():
    encoded = DQNStateEncoder().encode(make_rl_state())

    assert encoded.shape == (8,)


@pytest.mark.parametrize(
    ("energy", "expected"),
    [
        (EnergyLevel.LOW, [1, 0, 0]),
        (EnergyLevel.MEDIUM, [0, 1, 0]),
        (EnergyLevel.HIGH, [0, 0, 1]),
    ],
)
def test_encode_energy_level(energy, expected):
    encoded = DQNStateEncoder().encode(
        make_rl_state(energy=energy)
    )

    np.testing.assert_array_equal(encoded[:3], expected)


@pytest.mark.parametrize(
    ("resource", "expected"),
    [
        (ResourceProximity.ABSENT, [1, 0, 0]),
        (ResourceProximity.NEARBY, [0, 1, 0]),
        (ResourceProximity.FAR, [0, 0, 1]),
    ],
)
def test_encode_resource_proximity(resource, expected):
    encoded = DQNStateEncoder().encode(
        make_rl_state(resource=resource)
    )

    np.testing.assert_array_equal(encoded[3:6], expected)


@pytest.mark.parametrize(
    ("nearby_agent", "expected"),
    [
        (False, 0),
        (True, 1),
    ],
)
def test_encode_nearby_agent(nearby_agent, expected):
    encoded = DQNStateEncoder().encode(
        make_rl_state(nearby_agent=nearby_agent)
    )

    assert encoded[6] == expected


@pytest.mark.parametrize(
    ("boundary_danger", "expected"),
    [
        (False, 0),
        (True, 1),
    ],
)
def test_encode_boundary_danger(boundary_danger, expected):
    encoded = DQNStateEncoder().encode(
        make_rl_state(boundary_danger=boundary_danger)
    )

    assert encoded[7] == expected


def test_encode_returns_numpy_float_array():
    encoded = DQNStateEncoder().encode(make_rl_state())

    assert isinstance(encoded, np.ndarray)
    assert np.issubdtype(encoded.dtype, np.floating)


def test_one_hot_features_have_exactly_one_active_value():
    encoded = DQNStateEncoder().encode(make_rl_state())

    assert np.sum(encoded[:3]) == 1
    assert np.sum(encoded[3:6]) == 1


def test_encode_rejects_invalid_state():
    with pytest.raises(ValueError):
        DQNStateEncoder().encode("not an RLState")


@pytest.mark.parametrize(
    "state",
    [
        make_rl_state(energy="low"),
        make_rl_state(resource="nearby"),
        make_rl_state(nearby_agent=1),
        make_rl_state(boundary_danger=0),
    ],
)
def test_encode_rejects_invalid_state_features(state):
    with pytest.raises(ValueError):
        DQNStateEncoder().encode(state)


def test_dqn_network_returns_four_q_values():
    network = DQNQNetwork(hidden_size=16, seed=42)
    state = np.zeros(8, dtype=np.float32)

    q_values = network.forward(state)

    assert q_values.shape == (4,)


def test_dqn_network_returns_finite_values():
    network = DQNQNetwork(hidden_size=16, seed=42)
    state = np.ones(8, dtype=np.float32)

    q_values = network.forward(state)

    assert np.all(np.isfinite(q_values))


def test_dqn_network_returns_numpy_float_array():
    network = DQNQNetwork(hidden_size=16, seed=42)
    state = np.zeros(8, dtype=np.float32)

    q_values = network.forward(state)

    assert isinstance(q_values, np.ndarray)
    assert np.issubdtype(q_values.dtype, np.floating)


def test_dqn_network_initialization_is_reproducible():
    first_network = DQNQNetwork(hidden_size=16, seed=42)
    second_network = DQNQNetwork(hidden_size=16, seed=42)
    state = np.ones(8, dtype=np.float32)

    first_output = first_network.forward(state)
    second_output = second_network.forward(state)

    np.testing.assert_array_equal(first_output, second_output)


def test_dqn_network_supports_different_hidden_sizes():
    small_network = DQNQNetwork(hidden_size=8, seed=42)
    large_network = DQNQNetwork(hidden_size=32, seed=42)
    state = np.zeros(8, dtype=np.float32)

    assert small_network.forward(state).shape == (4,)
    assert large_network.forward(state).shape == (4,)


def test_dqn_network_rejects_invalid_input_shape():
    network = DQNQNetwork(hidden_size=16, seed=42)
    invalid_state = np.zeros(7, dtype=np.float32)

    with pytest.raises(ValueError):
        network.forward(invalid_state)


def test_dqn_network_action_order_matches_decision_types():
    assert DQNQNetwork.ACTION_ORDER == (
        DecisionType.SEEK_RESOURCE,
        DecisionType.AVOID_AGENT,
        DecisionType.AVOID_BOUNDARY,
        DecisionType.IDLE,
    )


def test_dqn_network_forward_with_cache_returns_hidden_activations():
    network = DQNQNetwork(hidden_size=16, seed=42)
    state = np.ones(8, dtype=np.float32)

    q_values, hidden_values = network.forward_with_cache(state)

    assert q_values.shape == (4,)
    assert hidden_values.shape == (16,)


def test_dqn_target_calculator_uses_reward_and_future_value():
    calculator = DQNTargetCalculator(discount_factor=0.9)

    state = RLState(
        EnergyLevel.LOW,
        ResourceProximity.NEARBY,
        False,
        False,
    )

    experience = Experience(
        state=state,
        action=DecisionType.SEEK_RESOURCE,
        reward=10.0,
        next_state=state,
        terminated=False,
    )

    next_q_values = np.array([4.0, 100.0, 80.0, 2.0])

    target = calculator.calculate(experience, next_q_values)

    assert target == pytest.approx(13.6)


def test_dqn_target_calculator_ignores_unavailable_actions():
    calculator = DQNTargetCalculator(discount_factor=0.9)

    state = RLState(
        EnergyLevel.LOW,
        ResourceProximity.ABSENT,
        False,
        False,
    )

    experience = Experience(
        state=state,
        action=DecisionType.IDLE,
        reward=5.0,
        next_state=state,
        terminated=False,
    )

    next_q_values = np.array([100.0, 200.0, 300.0, 2.0])

    target = calculator.calculate(experience, next_q_values)

    assert target == pytest.approx(6.8)


def test_dqn_target_calculator_uses_only_reward_for_terminal_state():
    calculator = DQNTargetCalculator(discount_factor=0.9)

    state = RLState(
        EnergyLevel.LOW,
        ResourceProximity.NEARBY,
        False,
        False,
    )

    experience = Experience(
        state=state,
        action=DecisionType.SEEK_RESOURCE,
        reward=-10.0,
        next_state=None,
        terminated=True,
    )

    target = calculator.calculate(experience)

    assert target == pytest.approx(-10.0)

def test_dqn_backpropagation_calculates_gradient_shapes():
    q_values = np.array([4.0, 2.0, 1.0, 3.0])
    hidden_values = np.zeros(16)
    inputs = np.zeros(8)
    weights_hidden_output = np.zeros((4, 16))

    gradients = calculate_dqn_gradients(
        q_values=q_values,
        target=6.0,
        action_index=0,
        hidden_values=hidden_values,
        inputs=inputs,
        weights_hidden_output=weights_hidden_output,
    )

    weights_input_hidden, bias_hidden, weights_hidden_output, bias_output = gradients

    assert weights_input_hidden.shape == (16, 8)
    assert bias_hidden.shape == (16,)
    assert weights_hidden_output.shape == (4, 16)
    assert bias_output.shape == (4,)


def test_dqn_backpropagation_updates_only_selected_output_gradient():
    q_values = np.array([4.0, 2.0, 1.0, 3.0])
    hidden_values = np.ones(16) * 0.5
    inputs = np.ones(8)
    weights_hidden_output = np.ones((4, 16))

    gradients = calculate_dqn_gradients(
        q_values=q_values,
        target=6.0,
        action_index=0,
        hidden_values=hidden_values,
        inputs=inputs,
        weights_hidden_output=weights_hidden_output,
    )

    bias_output_gradients = gradients[3]

    assert bias_output_gradients[0] == pytest.approx(-4.0)
    assert np.all(bias_output_gradients[1:] == 0.0)


def test_dqn_backpropagation_rejects_invalid_action_index():
    with pytest.raises(ValueError):
        calculate_dqn_gradients(
            q_values=np.array([4.0, 2.0, 1.0, 3.0]),
            target=6.0,
            action_index=4,
            hidden_values=np.ones(16),
            inputs=np.ones(8),
            weights_hidden_output=np.ones((4, 16)),
        )

def test_dqn_loss_calculator_returns_squared_td_error():
    calculator = DQNLossCalculator()

    q_values = np.array([4.0, 2.0, 1.0, 3.0])

    loss = calculator.calculate(
        q_values=q_values,
        target=6.0,
        action_index=0,
    )

    assert loss == pytest.approx(4.0)


def test_dqn_loss_calculator_uses_selected_action():
    calculator = DQNLossCalculator()

    q_values = np.array([4.0, 2.0, 1.0, 3.0])

    loss = calculator.calculate(
        q_values=q_values,
        target=6.0,
        action_index=1,
    )

    assert loss == pytest.approx(16.0)


def test_dqn_loss_calculator_rejects_invalid_action_index():
    calculator = DQNLossCalculator()

    with pytest.raises(ValueError):
        calculator.calculate(
            q_values=np.zeros(4),
            target=5.0,
            action_index=4,
        )


def test_dqn_loss_calculator_rejects_invalid_q_values():
    calculator = DQNLossCalculator()

    with pytest.raises(ValueError):
        calculator.calculate(
            q_values=np.zeros(3),
            target=5.0,
            action_index=0,
        )


def test_dqn_trainer_updates_network_weights():
    network = DQNQNetwork(hidden_size=16, seed=42)
    trainer = DQNTrainer(network=network)

    state = make_rl_state()

    experience = Experience(
        state=state,
        action=DecisionType.SEEK_RESOURCE,
        reward=10.0,
        next_state=state,
        terminated=False,
    )

    original_weights = network.weights_hidden_output.copy()

    loss = trainer.train_step(experience)

    assert loss >= 0
    assert not np.array_equal(
        network.weights_hidden_output,
        original_weights,
    )


def test_dqn_trainer_handles_terminal_experience():
    network = DQNQNetwork(hidden_size=16, seed=42)
    trainer = DQNTrainer(network=network)

    experience = Experience(
        state=make_rl_state(),
        action=DecisionType.IDLE,
        reward=5.0,
        next_state=None,
        terminated=True,
    )

    loss = trainer.train_step(experience)

    assert np.isfinite(loss)
    assert loss >= 0


def test_dqn_trainer_reduces_loss_on_repeated_experience():
    network = DQNQNetwork(hidden_size=16, seed=42)
    trainer = DQNTrainer(
        network=network,
        learning_rate=0.001,
    )

    state = make_rl_state()

    experience = Experience(
        state=state,
        action=DecisionType.SEEK_RESOURCE,
        reward=10.0,
        next_state=state,
        terminated=False,
    )

    initial_loss = trainer.train_step(experience)

    for _ in range(20):
        final_loss = trainer.train_step(experience)

    assert final_loss < initial_loss


def make_experience(reward):
    state = make_rl_state()

    return Experience(
        state=state,
        action=DecisionType.SEEK_RESOURCE,
        reward=float(reward),
        next_state=state,
        terminated=False,
    )


def test_replay_buffer_stores_experiences():
    buffer = ReplayBuffer(capacity=10)

    buffer.add(make_experience(1))
    buffer.add(make_experience(2))

    assert len(buffer) == 2


def test_replay_buffer_respects_capacity():
    buffer = ReplayBuffer(capacity=3)

    for reward in range(1, 5):
        buffer.add(make_experience(reward))

    assert len(buffer) == 3

    sampled = buffer.sample(3)
    rewards = sorted(experience.reward for experience in sampled)

    assert rewards == [2.0, 3.0, 4.0]


def test_replay_buffer_samples_requested_batch_size():
    buffer = ReplayBuffer(capacity=10)

    for reward in range(10):
        buffer.add(make_experience(reward))

    batch = buffer.sample(4)

    assert len(batch) == 4


def test_replay_buffer_sampling_has_no_duplicates():
    buffer = ReplayBuffer(capacity=10)

    for reward in range(10):
        buffer.add(make_experience(reward))

    batch = buffer.sample(5)
    rewards = [experience.reward for experience in batch]

    assert len(set(rewards)) == 5


def test_replay_buffer_sampling_is_reproducible():
    first = ReplayBuffer(capacity=10, seed=42)
    second = ReplayBuffer(capacity=10, seed=42)

    for reward in range(10):
        experience = make_experience(reward)
        first.add(experience)
        second.add(experience)

    first_batch = first.sample(5)
    second_batch = second.sample(5)

    assert first_batch == second_batch


def test_replay_buffer_rejects_invalid_capacity():
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=0)


def test_replay_buffer_rejects_invalid_experience():
    buffer = ReplayBuffer(capacity=10)

    with pytest.raises(ValueError):
        buffer.add("invalid")


def test_replay_buffer_rejects_oversized_batch():
    buffer = ReplayBuffer(capacity=10)
    buffer.add(make_experience(1))

    with pytest.raises(ValueError):
        buffer.sample(2)


def test_replay_buffer_rejects_empty_batch():
    buffer = ReplayBuffer(capacity=10)

    with pytest.raises(ValueError):
        buffer.sample(0)


def test_dqn_trainer_train_batch_returns_average_loss() -> None:
    trainer = DQNTrainer(network=DQNQNetwork(seed=42))

    experiences = [
        make_experience(5.0),
        make_experience(10.0),
    ]

    loss = trainer.train_batch(experiences)

    assert np.isfinite(loss)
    assert loss >= 0.0


def test_dqn_trainer_train_batch_updates_network() -> None:
    network = DQNQNetwork(seed=42)
    trainer = DQNTrainer(network=network)

    original_weights = network.weights_input_hidden.copy()

    trainer.train_batch([
        make_experience(5.0),
        make_experience(10.0),
    ])

    assert not np.array_equal(
        network.weights_input_hidden,
        original_weights,
    )


def test_dqn_trainer_train_batch_rejects_empty_batch() -> None:
    trainer = DQNTrainer(network=DQNQNetwork(seed=42))

    with pytest.raises(ValueError):
        trainer.train_batch([])


def test_dqn_trainer_train_batch_rejects_invalid_experience() -> None:
    trainer = DQNTrainer(network=DQNQNetwork(seed=42))

    with pytest.raises(ValueError):
        trainer.train_batch([make_experience(5.0), "invalid"])


def test_dqn_network_copy_weights_from() -> None:
    source = DQNQNetwork(seed=42)
    target = DQNQNetwork(seed=99)

    target.copy_weights_from(source)

    np.testing.assert_array_equal(
        target.weights_input_hidden,
        source.weights_input_hidden,
    )
    np.testing.assert_array_equal(
        target.bias_hidden,
        source.bias_hidden,
    )
    np.testing.assert_array_equal(
        target.weights_hidden_output,
        source.weights_hidden_output,
    )
    np.testing.assert_array_equal(
        target.bias_output,
        source.bias_output,
    )


def test_dqn_network_copy_weights_does_not_share_arrays() -> None:
    source = DQNQNetwork(seed=42)
    target = DQNQNetwork(seed=99)

    target.copy_weights_from(source)

    assert not np.shares_memory(
        target.weights_input_hidden,
        source.weights_input_hidden,
    )


def test_dqn_network_copy_weights_rejects_invalid_source() -> None:
    network = DQNQNetwork(seed=42)

    with pytest.raises(ValueError):
        network.copy_weights_from("invalid")


def test_dqn_network_copy_weights_rejects_different_architecture() -> None:
    source = DQNQNetwork(hidden_size=16, seed=42)
    target = DQNQNetwork(hidden_size=32, seed=99)

    with pytest.raises(ValueError):
        target.copy_weights_from(source)


def test_dqn_trainer_initializes_target_network() -> None:
    network = DQNQNetwork(seed=42)
    trainer = DQNTrainer(network=network)

    np.testing.assert_array_equal(
        trainer.target_network.weights_input_hidden,
        network.weights_input_hidden,
    )

    assert trainer.target_network is not network


def test_dqn_trainer_target_network_does_not_share_weights() -> None:
    network = DQNQNetwork(seed=42)
    trainer = DQNTrainer(network=network)

    assert not np.shares_memory(
        trainer.target_network.weights_input_hidden,
        network.weights_input_hidden,
    )


def test_dqn_trainer_synchronizes_target_network_periodically() -> None:
    network = DQNQNetwork(seed=42)
    trainer = DQNTrainer(
        network=network,
        target_sync_interval=2,
    )

    original_target_weights = (
        trainer.target_network.weights_input_hidden.copy()
    )

    trainer.train_batch([make_experience(5.0)])

    np.testing.assert_array_equal(
        trainer.target_network.weights_input_hidden,
        original_target_weights,
    )

    trainer.train_batch([make_experience(10.0)])

    np.testing.assert_array_equal(
        trainer.target_network.weights_input_hidden,
        network.weights_input_hidden,
    )


def test_dqn_trainer_rejects_invalid_target_sync_interval() -> None:
    with pytest.raises(ValueError):
        DQNTrainer(
            network=DQNQNetwork(seed=42),
            target_sync_interval=0,
        )
