import pytest

from arena.agents.action import ActionExecutor
from arena.agents.agent import Agent
from arena.agents.decision import AgentDecision, DecisionType
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation


def create_agent() -> Agent:
    return Agent(
        position=Vector2D(300, 300),
        velocity=Vector2D(0, 0),
    )


def test_seeking_resource_sets_velocity_towards_target() -> None:
    agent = create_agent()
    decision = AgentDecision(
        DecisionType.SEEK_RESOURCE,
        Vector2D(1, 0),
    )

    ActionExecutor().execute(agent, decision)

    assert agent.velocity == Vector2D(50, 0)


def test_avoiding_agent_sets_velocity_away_from_target() -> None:
    agent = create_agent()
    decision = AgentDecision(
        DecisionType.AVOID_AGENT,
        Vector2D(-1, 0),
    )

    ActionExecutor().execute(agent, decision)

    assert agent.velocity == Vector2D(-50, 0)


def test_avoiding_boundary_sets_inward_velocity() -> None:
    agent = create_agent()
    decision = AgentDecision(
        DecisionType.AVOID_BOUNDARY,
        Vector2D(0, 1),
    )

    ActionExecutor().execute(agent, decision)

    assert agent.velocity == Vector2D(0, 50)


def test_idle_decision_stops_agent() -> None:
    agent = Agent(
        position=Vector2D(300, 300),
        velocity=Vector2D(20, 10),
    )
    decision = AgentDecision(
        DecisionType.IDLE,
        Vector2D(0, 0),
    )

    ActionExecutor().execute(agent, decision)

    assert agent.velocity == Vector2D(0, 0)


def test_executor_normalizes_direction() -> None:
    agent = create_agent()
    decision = AgentDecision(
        DecisionType.SEEK_RESOURCE,
        Vector2D(3, 4),
    )

    ActionExecutor().execute(agent, decision)

    assert agent.velocity.x == pytest.approx(30)
    assert agent.velocity.y == pytest.approx(40)
    assert agent.velocity.magnitude() == pytest.approx(50)


def test_executor_uses_custom_movement_speed() -> None:
    agent = create_agent()
    decision = AgentDecision(
        DecisionType.SEEK_RESOURCE,
        Vector2D(1, 0),
    )

    ActionExecutor(movement_speed=80).execute(agent, decision)

    assert agent.velocity == Vector2D(80, 0)


def test_executor_rejects_zero_movement_speed() -> None:
    with pytest.raises(ValueError, match="Movement speed"):
        ActionExecutor(movement_speed=0)


def test_executor_rejects_negative_movement_speed() -> None:
    with pytest.raises(ValueError, match="Movement speed"):
        ActionExecutor(movement_speed=-10)


def test_dead_agent_is_not_given_a_new_action() -> None:
    agent = Agent(
        position=Vector2D(300, 300),
        velocity=Vector2D(10, 5),
        energy=0,
    )
    decision = AgentDecision(
        DecisionType.SEEK_RESOURCE,
        Vector2D(1, 0),
    )

    ActionExecutor().execute(agent, decision)

    assert agent.velocity == Vector2D(10, 5)


def test_simulation_executes_agent_decision() -> None:
    simulation = Simulation()
    agent = create_agent()
    resource = Resource(position=Vector2D(500, 300))

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    decision = simulation.execute_agent_action(agent)

    assert decision.action == DecisionType.SEEK_RESOURCE
    assert agent.velocity == Vector2D(50, 0)


def test_executed_action_moves_agent_during_simulation_update() -> None:
    simulation = Simulation()
    agent = create_agent()
    resource = Resource(position=Vector2D(500, 300))

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.execute_agent_action(agent)
    simulation.update(1.0)

    assert agent.position == Vector2D(350, 300)


def test_simulation_rejects_foreign_agent() -> None:
    simulation = Simulation()
    foreign_agent = create_agent()

    with pytest.raises(ValueError, match="belong"):
        simulation.execute_agent_action(foreign_agent)
