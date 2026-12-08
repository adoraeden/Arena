import pytest

from arena.agents.agent import Agent
from arena.agents.decision import DecisionSystem, DecisionType, RandomPolicy
from arena.agents.perception import AgentPerception
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation


def create_perception(**overrides: float) -> AgentPerception:
    values = {
        "energy_ratio": 0.5,
        "resource_distance": 0.2,
        "resource_direction_x": 1.0,
        "resource_direction_y": 0.0,
        "agent_distance": 1.0,
        "agent_direction_x": 0.0,
        "agent_direction_y": 0.0,
        "left_boundary_distance": 0.5,
        "right_boundary_distance": 0.5,
        "top_boundary_distance": 0.5,
        "bottom_boundary_distance": 0.5,
    }
    values.update(overrides)
    return AgentPerception(**values)


def test_agent_seeks_nearest_resource() -> None:
    decision = DecisionSystem().decide(create_perception())

    assert decision.action == DecisionType.SEEK_RESOURCE
    assert decision.direction == Vector2D(1.0, 0.0)


def test_agent_avoids_nearby_agent() -> None:
    perception = create_perception(
        agent_distance=0.05,
        agent_direction_x=1.0,
        agent_direction_y=0.0,
    )

    decision = DecisionSystem().decide(perception)

    assert decision.action == DecisionType.AVOID_AGENT
    assert decision.direction == Vector2D(-1.0, 0.0)


def test_agent_ignores_distant_agent() -> None:
    perception = create_perception(agent_distance=0.5)

    decision = DecisionSystem().decide(perception)

    assert decision.action == DecisionType.SEEK_RESOURCE


def test_agent_avoids_left_boundary() -> None:
    perception = create_perception(left_boundary_distance=0.05)

    decision = DecisionSystem().decide(perception)

    assert decision.action == DecisionType.AVOID_BOUNDARY
    assert decision.direction == Vector2D(1.0, 0.0)


def test_agent_avoids_right_boundary() -> None:
    perception = create_perception(right_boundary_distance=0.05)

    decision = DecisionSystem().decide(perception)

    assert decision.action == DecisionType.AVOID_BOUNDARY
    assert decision.direction == Vector2D(-1.0, 0.0)


def test_agent_avoids_top_boundary() -> None:
    perception = create_perception(top_boundary_distance=0.05)

    decision = DecisionSystem().decide(perception)

    assert decision.action == DecisionType.AVOID_BOUNDARY
    assert decision.direction == Vector2D(0.0, 1.0)


def test_agent_avoids_bottom_boundary() -> None:
    perception = create_perception(bottom_boundary_distance=0.05)

    decision = DecisionSystem().decide(perception)

    assert decision.action == DecisionType.AVOID_BOUNDARY
    assert decision.direction == Vector2D(0.0, -1.0)


def test_agent_avoids_corner_with_normalized_direction() -> None:
    perception = create_perception(
        left_boundary_distance=0.05,
        top_boundary_distance=0.05,
    )

    decision = DecisionSystem().decide(perception)

    expected = 1 / (2**0.5)

    assert decision.action == DecisionType.AVOID_BOUNDARY
    assert decision.direction.x == pytest.approx(expected)
    assert decision.direction.y == pytest.approx(expected)
    assert decision.direction.magnitude() == pytest.approx(1.0)


def test_agent_idles_when_no_target_is_available() -> None:
    perception = create_perception(
        resource_distance=1.0,
        resource_direction_x=0.0,
        resource_direction_y=0.0,
    )

    decision = DecisionSystem().decide(perception)

    assert decision.action == DecisionType.IDLE
    assert decision.direction == Vector2D(0.0, 0.0)


def test_invalid_boundary_threshold_is_rejected() -> None:
    with pytest.raises(ValueError, match="Boundary threshold"):
        DecisionSystem(boundary_threshold=1.5)


def test_invalid_agent_avoidance_threshold_is_rejected() -> None:
    with pytest.raises(ValueError, match="Agent avoidance threshold"):
        DecisionSystem(agent_avoidance_threshold=-0.1)

def test_simulation_decides_using_agent_perception() -> None:
    simulation = Simulation()

    agent = Agent(
        position=Vector2D(500, 350),
        velocity=Vector2D(0, 0),
    )

    resource = Resource(
        position=Vector2D(700, 350),
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    decision = simulation.decide_agent(agent)

    assert decision.action == DecisionType.SEEK_RESOURCE
    assert decision.direction == Vector2D(1.0, 0.0)
    assert agent.position == Vector2D(500, 350)


def test_random_policy_returns_valid_decision() -> None:
    policy = RandomPolicy(seed=42)

    decision = policy.decide(create_perception())

    assert decision.action in tuple(DecisionType)
    assert isinstance(decision.direction, Vector2D)


def test_random_policy_is_reproducible_with_same_seed() -> None:
    first_policy = RandomPolicy(seed=42)
    second_policy = RandomPolicy(seed=42)

    first_decisions = [
        first_policy.decide(create_perception())
        for _ in range(20)
    ]

    second_decisions = [
        second_policy.decide(create_perception())
        for _ in range(20)
    ]

    assert first_decisions == second_decisions


def test_random_policy_can_select_idle() -> None:
    policy = RandomPolicy(seed=42)

    perception = create_perception(
        resource_direction_x=0.0,
        resource_direction_y=0.0,
    )

    decision = policy.decide(perception)

    assert decision.action == DecisionType.IDLE