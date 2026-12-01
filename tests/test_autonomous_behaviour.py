import pytest

from arena.agents.agent import Agent
from arena.agents.decision import DecisionType
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation


def create_agent(
    position: Vector2D,
    velocity: Vector2D | None = None,
    energy: float = 100.0,
) -> Agent:
    return Agent(
        position=position,
        velocity=velocity or Vector2D(0, 0),
        energy=energy,
    )


def test_autonomous_agent_seeks_resource_and_moves() -> None:
    simulation = Simulation()
    agent = create_agent(Vector2D(300, 300))
    resource = Resource(position=Vector2D(500, 300))

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update_autonomous(1.0)

    assert agent.velocity == Vector2D(50, 0)
    assert agent.position == Vector2D(350, 300)
    assert simulation.elapsed_time == 1.0


def test_agent_reconsiders_decision_on_next_update() -> None:
    simulation = Simulation()
    agent = create_agent(Vector2D(300, 300))

    simulation.add_agent(agent)
    simulation.add_resource(Resource(position=Vector2D(500, 300)))

    simulation.update_autonomous(1.0)

    assert agent.position == Vector2D(350, 300)

    # Remove the resource before the next decision.
    simulation.resources.clear()

    simulation.update_autonomous(1.0)

    assert agent.velocity == Vector2D(0, 0)
    assert agent.position == Vector2D(350, 300)


def test_nearby_agents_automatically_avoid_each_other() -> None:
    simulation = Simulation()

    first = create_agent(Vector2D(300, 300))
    second = create_agent(Vector2D(350, 300))

    simulation.add_agent(first)
    simulation.add_agent(second)

    simulation.update_autonomous(1.0)

    assert first.velocity == Vector2D(-50, 0)
    assert second.velocity == Vector2D(50, 0)

    assert first.position == Vector2D(250, 300)
    assert second.position == Vector2D(400, 300)


def test_agent_automatically_avoids_world_boundary() -> None:
    simulation = Simulation()
    agent = create_agent(Vector2D(20, 300))

    simulation.add_agent(agent)

    simulation.update_autonomous(1.0)

    assert agent.velocity == Vector2D(50, 0)
    assert agent.position == Vector2D(70, 300)


def test_agent_without_targets_automatically_idles() -> None:
    simulation = Simulation()
    agent = create_agent(
        Vector2D(300, 300),
        velocity=Vector2D(10, 0),
    )

    simulation.add_agent(agent)

    simulation.update_autonomous(1.0)

    assert agent.velocity == Vector2D(0, 0)
    assert agent.position == Vector2D(300, 300)


def test_dead_agents_are_skipped_by_autonomous_updates() -> None:
    simulation = Simulation()
    agent = create_agent(
        Vector2D(300, 300),
        velocity=Vector2D(10, 0),
        energy=0,
    )

    simulation.add_agent(agent)

    simulation.update_autonomous(1.0)

    assert not agent.alive
    assert agent.position == Vector2D(300, 300)


def test_negative_delta_time_does_not_change_agent_state() -> None:
    simulation = Simulation()
    agent = create_agent(
        Vector2D(300, 300),
        velocity=Vector2D(10, 0),
    )

    simulation.add_agent(agent)
    simulation.add_resource(Resource(position=Vector2D(500, 300)))

    with pytest.raises(ValueError, match="Delta time"):
        simulation.update_autonomous(-1.0)

    assert agent.position == Vector2D(300, 300)
    assert agent.velocity == Vector2D(10, 0)
    assert simulation.elapsed_time == 0.0
