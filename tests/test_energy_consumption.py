import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation


def create_agent(energy=100.0):
    return Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        energy=energy,
    )


def test_simulation_has_default_energy_consumption_rate():
    simulation = Simulation()

    assert simulation.energy_consumption_rate == 1.0


def test_simulation_accepts_custom_energy_consumption_rate():
    simulation = Simulation(energy_consumption_rate=2.5)

    assert simulation.energy_consumption_rate == 2.5


def test_simulation_rejects_negative_energy_consumption_rate():
    with pytest.raises(ValueError):
        Simulation(energy_consumption_rate=-1)


def test_simulation_accepts_zero_energy_consumption_rate():
    simulation = Simulation(energy_consumption_rate=0)

    assert simulation.energy_consumption_rate == 0


def test_agent_consumes_energy_over_one_second():
    simulation = Simulation()
    agent = create_agent()

    simulation.add_agent(agent)
    simulation.update(1.0)

    assert agent.energy == pytest.approx(99.0)


def test_agent_consumes_energy_proportionally_to_time():
    simulation = Simulation()
    agent = create_agent()

    simulation.add_agent(agent)
    simulation.update(0.5)

    assert agent.energy == pytest.approx(99.5)


def test_agent_consumes_energy_across_multiple_updates():
    simulation = Simulation()
    agent = create_agent()

    simulation.add_agent(agent)
    simulation.update(2.0)
    simulation.update(3.0)

    assert agent.energy == pytest.approx(95.0)


def test_energy_consumption_applies_to_all_agents():
    simulation = Simulation()

    first = create_agent()
    second = create_agent()

    simulation.add_agent(first)
    simulation.add_agent(second)

    simulation.update(5.0)

    assert first.energy == pytest.approx(95.0)
    assert second.energy == pytest.approx(95.0)


def test_energy_cannot_drop_below_zero():
    simulation = Simulation()
    agent = create_agent(energy=2.0)

    simulation.add_agent(agent)
    simulation.update(5.0)

    assert agent.energy == 0


def test_depleted_agent_stays_at_zero_energy():
    simulation = Simulation()
    agent = create_agent(energy=2.0)

    simulation.add_agent(agent)
    simulation.update(5.0)
    simulation.update(5.0)

    assert agent.energy == 0


def test_zero_delta_time_does_not_consume_energy():
    simulation = Simulation()
    agent = create_agent()

    simulation.add_agent(agent)
    simulation.update(0.0)

    assert agent.energy == 100.0


def test_zero_consumption_rate_preserves_energy():
    simulation = Simulation(energy_consumption_rate=0)
    agent = create_agent()

    simulation.add_agent(agent)
    simulation.update(10.0)

    assert agent.energy == 100.0


def test_custom_consumption_rate_changes_energy_correctly():
    simulation = Simulation(energy_consumption_rate=4.0)
    agent = create_agent()

    simulation.add_agent(agent)
    simulation.update(5.0)

    assert agent.energy == pytest.approx(80.0)


def test_energy_consumption_does_not_change_collected_resources():
    simulation = Simulation()
    agent = create_agent()

    agent.receive_resources(25)
    simulation.add_agent(agent)
    simulation.update(10.0)

    assert agent.energy == pytest.approx(90.0)
    assert agent.resources_collected == 25


def test_survival_time_stops_when_energy_runs_out_mid_step():
    simulation = Simulation(energy_consumption_rate=2.0)
    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(2, 0),
        energy=1.0,
    )
    simulation.add_agent(agent)

    simulation.update(1.0)

    assert agent.energy == pytest.approx(0.0)
    assert not agent.alive
    assert agent.survival_time == pytest.approx(0.5)
    assert agent.position.x == pytest.approx(101.0)


def test_agent_dies_at_end_of_step_when_energy_is_exactly_depleted():
    simulation = Simulation(energy_consumption_rate=2.0)
    agent = create_agent(energy=2.0)
    simulation.add_agent(agent)

    simulation.update(1.0)

    assert agent.energy == pytest.approx(0.0)
    assert not agent.alive
    assert agent.survival_time == pytest.approx(1.0)


def test_zero_energy_consumption_rate_allows_full_survival_time():
    simulation = Simulation(energy_consumption_rate=0.0)
    agent = create_agent()
    simulation.add_agent(agent)

    simulation.update(2.0)

    assert agent.alive
    assert agent.energy == pytest.approx(100.0)
    assert agent.survival_time == pytest.approx(2.0)


def test_agent_only_collects_resources_while_alive():
    simulation = Simulation(
        energy_consumption_rate=2.0,
        collection_rate=10.0,
    )

    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        energy=1.0,
    )

    resource = Resource(
        position=Vector2D(100, 100),
        quantity=100,
        radius=5,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(1.0)

    assert not agent.alive
    assert agent.survival_time == pytest.approx(0.5)
    assert agent.resources_collected == pytest.approx(5.0)
    assert resource.quantity == pytest.approx(95.0)



def test_collecting_resources_restores_agent_energy():
    simulation = Simulation(
        collection_rate=10.0,
        energy_consumption_rate=1.0,
    )
    agent = create_agent(energy=50.0)
    resource = Resource(
        position=Vector2D(100, 100),
        quantity=100.0,
        regeneration_rate=0.0,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(1.0)

    assert agent.resources_collected == pytest.approx(10.0)
    assert agent.energy == pytest.approx(69.0)


def test_resource_energy_conversion_rate_is_configurable():
    simulation = Simulation(
        collection_rate=10.0,
        energy_consumption_rate=1.0,
        energy_per_resource=3.0,
    )
    agent = create_agent(energy=50.0)
    resource = Resource(
        position=Vector2D(100, 100),
        quantity=100.0,
        regeneration_rate=0.0,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(1.0)

    assert agent.resources_collected == pytest.approx(10.0)
    assert agent.energy == pytest.approx(79.0)


def test_resource_collection_does_not_exceed_maximum_energy():
    simulation = Simulation(
        collection_rate=10.0,
        energy_consumption_rate=1.0,
        energy_per_resource=2.0,
    )
    agent = create_agent(energy=95.0)
    resource = Resource(
        position=Vector2D(100, 100),
        quantity=100.0,
        regeneration_rate=0.0,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(1.0)

    assert agent.energy == pytest.approx(100.0)


def test_agent_without_resource_collection_only_consumes_energy():
    simulation = Simulation(
        energy_consumption_rate=1.0,
        energy_per_resource=2.0,
    )
    agent = create_agent(energy=50.0)

    simulation.add_agent(agent)
    simulation.update(1.0)

    assert agent.energy == pytest.approx(49.0)


def test_dead_agent_does_not_receive_energy_from_resources():
    simulation = Simulation(
        energy_consumption_rate=1.0,
        energy_per_resource=2.0,
    )
    agent = create_agent(energy=0.0)
    resource = Resource(
        position=Vector2D(100, 100),
        quantity=100.0,
        regeneration_rate=0.0,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(1.0)

    assert agent.energy == 0.0
    assert agent.alive is False