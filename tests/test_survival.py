import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation


def create_agent(energy=100.0, velocity=None):
    return Agent(
        position=Vector2D(100, 100),
        velocity=velocity or Vector2D(0, 0),
        energy=energy,
    )


def test_agent_starts_alive_with_positive_energy():
    agent = create_agent()

    assert agent.alive is True


def test_agent_with_zero_initial_energy_starts_dead():
    agent = create_agent(energy=0)

    assert agent.alive is False


def test_agent_can_be_created_as_dead():
    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        alive=False,
    )

    assert agent.alive is False


def test_agent_dies_when_energy_reaches_zero():
    agent = create_agent(energy=10)

    agent.consume_energy(10)

    assert agent.energy == 0
    assert agent.alive is False


def test_agent_dies_when_consumption_exceeds_available_energy():
    agent = create_agent(energy=5)

    consumed = agent.consume_energy(20)

    assert consumed == 5
    assert agent.energy == 0
    assert agent.alive is False


def test_dead_agent_cannot_move():
    agent = create_agent(
        energy=0,
        velocity=Vector2D(10, 5),
    )
    original_position = agent.position

    agent.update(2.0)

    assert agent.position == original_position


def test_dead_agent_cannot_collect_resources():
    agent = create_agent(energy=0)

    agent.receive_resources(25)

    assert agent.resources_collected == 0


def test_dead_agent_cannot_consume_energy():
    agent = create_agent(energy=0)

    consumed = agent.consume_energy(10)

    assert consumed == 0
    assert agent.energy == 0


def test_dead_agent_cannot_be_revived():
    agent = create_agent(energy=0)

    restored = agent.restore_energy(50)

    assert restored == 0
    assert agent.energy == 0
    assert agent.alive is False


def test_dead_agent_rejects_negative_energy_consumption():
    agent = create_agent(energy=0)

    with pytest.raises(ValueError):
        agent.consume_energy(-5)


def test_dead_agent_rejects_negative_energy_restoration():
    agent = create_agent(energy=0)

    with pytest.raises(ValueError):
        agent.restore_energy(-5)


def test_simulation_counts_surviving_agents():
    simulation = Simulation()

    simulation.add_agent(create_agent())
    simulation.add_agent(create_agent())

    assert simulation.surviving_agent_count == 2


def test_simulation_counts_dead_agents():
    simulation = Simulation()

    simulation.add_agent(create_agent())
    simulation.add_agent(create_agent(energy=0))

    assert simulation.dead_agent_count == 1


def test_simulation_counts_change_when_agent_dies():
    simulation = Simulation()
    agent = create_agent(energy=2)

    simulation.add_agent(agent)

    assert simulation.surviving_agent_count == 1
    assert simulation.dead_agent_count == 0

    simulation.update(2.0)

    assert simulation.surviving_agent_count == 0
    assert simulation.dead_agent_count == 1


def test_simulation_does_not_move_dead_agents():
    simulation = Simulation()
    agent = create_agent(
        energy=0,
        velocity=Vector2D(10, 5),
    )

    simulation.add_agent(agent)
    original_position = agent.position

    simulation.update(2.0)

    assert agent.position == original_position


def test_simulation_does_not_collect_resources_for_dead_agents():
    simulation = Simulation()

    agent = create_agent(energy=0)
    resource = Resource(
        position=Vector2D(100, 100),
        quantity=100,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(1.0)

    assert agent.resources_collected == 0
    assert resource.quantity == 100


def test_dead_agent_does_not_consume_energy_during_simulation():
    simulation = Simulation()
    agent = create_agent(energy=0)

    simulation.add_agent(agent)
    simulation.update(10.0)

    assert agent.energy == 0
    assert agent.alive is False


def test_living_agent_can_still_move_and_consume_energy():
    simulation = Simulation()

    agent = create_agent(
        energy=100,
        velocity=Vector2D(10, 5),
    )

    simulation.add_agent(agent)
    simulation.update(2.0)

    assert agent.position == Vector2D(120, 110)
    assert agent.energy == pytest.approx(98)
    assert agent.alive is True


def test_dead_agent_remains_dead_after_future_updates():
    simulation = Simulation()
    agent = create_agent(energy=1)

    simulation.add_agent(agent)

    simulation.update(2.0)
    simulation.update(5.0)

    assert agent.alive is False
    assert agent.energy == 0
    assert simulation.dead_agent_count == 1
