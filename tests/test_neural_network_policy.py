
import numpy as np

from arena.agents.decision import DecisionType
from arena.agents.perception import AgentPerception
from arena.intelligence.network import FeedForwardNetwork
from arena.intelligence.policy import NeuralNetworkPolicy


def test_policy_selects_action_with_highest_network_output():
    network = FeedForwardNetwork(
        input_size=11,
        hidden_size=16,
        output_size=4,
        seed=42,
    )

    network.forward = lambda inputs: np.array([0.1, 0.8, 0.2, 0.3])

    policy = NeuralNetworkPolicy(network)

    perception = AgentPerception(
        energy_ratio=1.0,
        resource_distance=0.5,
        resource_direction_x=1.0,
        resource_direction_y=0.0,
        agent_distance=0.05,
        agent_direction_x=0.0,
        agent_direction_y=1.0,
        left_boundary_distance=0.5,
        right_boundary_distance=0.5,
        top_boundary_distance=0.5,
        bottom_boundary_distance=0.5,
    )

    decision = policy.decide(perception)

    assert decision.action == DecisionType.AVOID_AGENT



def test_policy_moves_toward_resource_when_selected():
    network = FeedForwardNetwork(
        input_size=11,
        hidden_size=16,
        output_size=4,
        seed=42,
    )
    network.forward = lambda inputs: np.array([0.9, 0.1, 0.2, 0.3])

    policy = NeuralNetworkPolicy(network)

    perception = AgentPerception(
        energy_ratio=1.0,
        resource_distance=0.5,
        resource_direction_x=1.0,
        resource_direction_y=0.0,
        agent_distance=0.5,
        agent_direction_x=0.0,
        agent_direction_y=1.0,
        left_boundary_distance=0.5,
        right_boundary_distance=0.5,
        top_boundary_distance=0.5,
        bottom_boundary_distance=0.5,
    )

    decision = policy.decide(perception)

    assert decision.action == DecisionType.SEEK_RESOURCE
    assert decision.direction.x == 1.0
    assert decision.direction.y == 0.0


def test_policy_moves_away_from_agent_when_selected():
    network = FeedForwardNetwork(
        input_size=11,
        hidden_size=16,
        output_size=4,
        seed=42,
    )
    network.forward = lambda inputs: np.array([0.1, 0.9, 0.2, 0.3])

    policy = NeuralNetworkPolicy(network)

    perception = AgentPerception(
        energy_ratio=1.0,
        resource_distance=0.5,
        resource_direction_x=1.0,
        resource_direction_y=0.0,
        agent_distance=0.05,
        agent_direction_x=0.0,
        agent_direction_y=1.0,
        left_boundary_distance=0.5,
        right_boundary_distance=0.5,
        top_boundary_distance=0.5,
        bottom_boundary_distance=0.5,
    )

    decision = policy.decide(perception)

    assert decision.action == DecisionType.AVOID_AGENT
    assert decision.direction.x == 0.0
    assert decision.direction.y == -1.0


def test_policy_stays_still_when_idle_is_selected():
    network = FeedForwardNetwork(
        input_size=11,
        hidden_size=16,
        output_size=4,
        seed=42,
    )
    network.forward = lambda inputs: np.array([0.1, 0.2, 0.3, 0.9])

    policy = NeuralNetworkPolicy(network)

    perception = AgentPerception(
        energy_ratio=1.0,
        resource_distance=0.5,
        resource_direction_x=1.0,
        resource_direction_y=0.0,
        agent_distance=0.5,
        agent_direction_x=0.0,
        agent_direction_y=1.0,
        left_boundary_distance=0.5,
        right_boundary_distance=0.5,
        top_boundary_distance=0.5,
        bottom_boundary_distance=0.5,
    )

    decision = policy.decide(perception)

    assert decision.action == DecisionType.IDLE
    assert decision.direction.x == 0.0
    assert decision.direction.y == 0.0



def test_policy_moves_inward_when_boundary_avoidance_is_selected():
    network = FeedForwardNetwork(
        input_size=11,
        hidden_size=16,
        output_size=4,
        seed=42,
    )
    network.forward = lambda inputs: np.array([0.1, 0.2, 0.9, 0.3])

    policy = NeuralNetworkPolicy(network)

    perception = AgentPerception(
        energy_ratio=1.0,
        resource_distance=0.5,
        resource_direction_x=1.0,
        resource_direction_y=0.0,
        agent_distance=0.5,
        agent_direction_x=0.0,
        agent_direction_y=1.0,
        left_boundary_distance=0.05,
        right_boundary_distance=0.5,
        top_boundary_distance=0.05,
        bottom_boundary_distance=0.5,
    )

    decision = policy.decide(perception)

    assert decision.action == DecisionType.AVOID_BOUNDARY
    assert decision.direction.x > 0
    assert decision.direction.y > 0


def test_policy_rejects_network_with_invalid_input_size():
    network = FeedForwardNetwork(
        input_size=10,
        hidden_size=16,
        output_size=4,
        seed=42,
    )

    try:
        NeuralNetworkPolicy(network)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid input size.")



def test_policy_rejects_network_with_invalid_output_size():
    network = FeedForwardNetwork(
        input_size=11,
        hidden_size=16,
        output_size=3,
        seed=42,
    )

    try:
        NeuralNetworkPolicy(network)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid output size.")

def test_policy_ignores_unavailable_actions():
    network = FeedForwardNetwork(
        input_size=11,
        hidden_size=16,
        output_size=4,
        seed=42,
    )

    network.forward = lambda inputs: np.array([0.1, 0.9, 0.8, 0.2])

    policy = NeuralNetworkPolicy(network)

    perception = AgentPerception(
        energy_ratio=1.0,
        resource_distance=0.5,
        resource_direction_x=1.0,
        resource_direction_y=0.0,
        agent_distance=0.5,
        agent_direction_x=0.0,
        agent_direction_y=0.0,
        left_boundary_distance=0.5,
        right_boundary_distance=0.5,
        top_boundary_distance=0.5,
        bottom_boundary_distance=0.5,
    )

    decision = policy.decide(perception)

    assert decision.action == DecisionType.IDLE