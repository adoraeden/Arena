import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation


def test_simulation_starts_empty():
    simulation = Simulation()

    assert simulation.agents == []
    assert simulation.resources == []
    assert simulation.elapsed_time == 0.0


def test_simulation_can_add_agents():
    simulation = Simulation()
    agent = Agent(Vector2D(100, 100), Vector2D(2, 1))

    simulation.add_agent(agent)

    assert len(simulation.agents) == 1
    assert simulation.agents[0] is agent


def test_simulation_can_add_resources():
    simulation = Simulation()
    resource = Resource(Vector2D(200, 200))

    simulation.add_resource(resource)

    assert len(simulation.resources) == 1
    assert simulation.resources[0] is resource


def test_simulation_updates_all_agents():
    simulation = Simulation()

    first = Agent(Vector2D(100, 100), Vector2D(2, 1))
    second = Agent(Vector2D(200, 150), Vector2D(-1, 2))

    simulation.add_agent(first)
    simulation.add_agent(second)

    simulation.update(1.0)

    assert first.position == Vector2D(102, 101)
    assert second.position == Vector2D(199, 152)


def test_simulation_tracks_elapsed_time():
    simulation = Simulation()

    simulation.update(0.5)
    simulation.update(1.5)

    assert simulation.elapsed_time == pytest.approx(2.0)


def test_simulation_rejects_negative_delta_time():
    simulation = Simulation()
    agent = Agent(Vector2D(100, 100), Vector2D(2, 1))
    simulation.add_agent(agent)

    with pytest.raises(ValueError):
        simulation.update(-1.0)

    assert agent.position == Vector2D(100, 100)
    assert simulation.elapsed_time == 0.0


def test_separate_simulations_have_separate_agent_lists():
    first = Simulation()
    second = Simulation()

    first.add_agent(Agent(Vector2D(100, 100), Vector2D(1, 1)))

    assert len(first.agents) == 1
    assert len(second.agents) == 0


def test_separate_simulations_have_separate_resource_lists():
    first = Simulation()
    second = Simulation()

    first.add_resource(Resource(Vector2D(100, 100)))

    assert len(first.resources) == 1
    assert len(second.resources) == 0


def test_simulation_rejects_zero_collection_rate():
    with pytest.raises(ValueError):
        Simulation(collection_rate=0)


def test_simulation_rejects_negative_collection_rate():
    with pytest.raises(ValueError):
        Simulation(collection_rate=-1)


def test_agent_collects_resource_when_circles_overlap():
    simulation = Simulation(collection_rate=10)

    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        radius=8,
    )

    resource = Resource(
        position=Vector2D(110, 100),
        quantity=100,
        radius=5,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(0.5)

    assert agent.resources_collected == pytest.approx(5)
    assert resource.quantity == pytest.approx(95)


def test_agent_does_not_collect_resource_when_out_of_range():
    simulation = Simulation()

    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))
    resource = Resource(Vector2D(200, 200))

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(1.0)

    assert agent.resources_collected == 0
    assert resource.quantity == 100


def test_agent_collects_resource_after_moving_into_range():
    simulation = Simulation()

    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(10, 0),
    )

    resource = Resource(
        position=Vector2D(120, 100),
        quantity=100,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(1.0)

    assert agent.position == Vector2D(110, 100)
    assert agent.resources_collected == pytest.approx(10)
    assert resource.quantity == pytest.approx(90)


def test_agent_cannot_collect_more_than_resource_quantity():
    simulation = Simulation(collection_rate=20)

    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))
    resource = Resource(
        Vector2D(100, 100),
        quantity=5,
        regeneration_rate=0,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(1.0)

    assert agent.resources_collected == 5
    assert resource.quantity == 0


def test_depleted_resource_cannot_be_collected_again():
    simulation = Simulation(collection_rate=10)

    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))
    resource = Resource(
        Vector2D(100, 100),
        quantity=5,
        regeneration_rate=0,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(1.0)
    simulation.update(1.0)

    assert agent.resources_collected == 5
    assert resource.quantity == 0


def test_zero_delta_time_does_not_collect_resources():
    simulation = Simulation()

    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))
    resource = Resource(Vector2D(100, 100))

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(0.0)

    assert agent.resources_collected == 0
    assert resource.quantity == 100


def test_simulation_automatically_spawns_resources():
    simulation = Simulation()

    assert len(simulation.resources) == 0

    simulation.update(4.0)

    assert len(simulation.resources) == 0

    simulation.update(1.0)

    assert len(simulation.resources) == 2


def test_simulation_spawns_resources_over_time():
    simulation = Simulation()

    simulation.update(5.0)

    assert len(simulation.resources) == 2

    simulation.update(5.0)

    assert len(simulation.resources) == 4


def test_simulation_spawning_respects_active_resource_limit():
    simulation = Simulation()

    simulation.resource_spawner.max_active_resources = 2

    simulation.update(5.0)
    simulation.update(5.0)

    assert len(simulation.resources) == 2


def test_simulation_preserves_initial_resources():
    simulation = Simulation()

    initial_resource = Resource(
        position=Vector2D(100, 100),
        quantity=100.0,
    )
    simulation.add_resource(initial_resource)

    simulation.update(5.0)

    assert initial_resource in simulation.resources
    assert len(simulation.resources) == 3


def test_agent_can_collect_resource_again_after_regeneration():
    simulation = Simulation(collection_rate=10)

    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))
    resource = Resource(
        Vector2D(100, 100),
        quantity=5,
        regeneration_rate=2,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    # First update: agent collects the original resource.
    simulation.update(0.5)

    assert agent.resources_collected == pytest.approx(5)
    assert resource.quantity == pytest.approx(1)

    # Second update: the resource recovers before the agent collects again.
    simulation.update(1.0)

    assert agent.resources_collected == pytest.approx(8)
    assert resource.quantity == pytest.approx(0)


def test_simulation_tracks_resource_population_statistics():
    simulation = Simulation()

    simulation.add_resource(Resource(Vector2D(100, 100), quantity=100))
    simulation.add_resource(Resource(Vector2D(200, 200), quantity=40))
    simulation.add_resource(Resource(Vector2D(300, 300), quantity=0))
    simulation.add_resource(Resource(Vector2D(400, 400), quantity=70))

    assert simulation.total_resource_count == 4
    assert simulation.full_resource_count == 1
    assert simulation.available_resource_count == 2
    assert simulation.depleted_resource_count == 1
    assert simulation.total_resource_quantity == pytest.approx(210)
    assert simulation.average_resource_quantity == pytest.approx(52.5)


def test_empty_simulation_has_zero_resource_statistics():
    simulation = Simulation()

    assert simulation.total_resource_count == 0
    assert simulation.full_resource_count == 0
    assert simulation.available_resource_count == 0
    assert simulation.depleted_resource_count == 0
    assert simulation.total_resource_quantity == 0
    assert simulation.average_resource_quantity == 0


def test_resource_statistics_update_after_harvesting():
    simulation = Simulation()

    resource = Resource(
        Vector2D(100, 100),
        quantity=100,
        regeneration_rate=0,
    )
    simulation.add_resource(resource)

    resource.harvest(100)

    assert simulation.full_resource_count == 0
    assert simulation.depleted_resource_count == 1
    assert simulation.total_resource_quantity == 0


def test_simulation_analytics_tracks_actual_harvesting():
    simulation = Simulation(collection_rate=10)

    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))
    resource = Resource(
        Vector2D(100, 100),
        quantity=5,
        regeneration_rate=0,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)
    simulation.update(1.0)

    assert simulation.resource_analytics.total_harvested == pytest.approx(5)


def test_simulation_analytics_tracks_regeneration():
    simulation = Simulation()

    resource = Resource(
        Vector2D(100, 100),
        quantity=50,
        regeneration_rate=2,
    )
    simulation.add_resource(resource)

    simulation.update(3.0)

    assert simulation.resource_analytics.total_regenerated == pytest.approx(6)


def test_simulation_analytics_tracks_dynamic_spawning():
    simulation = Simulation()

    simulation.update(5.0)

    assert simulation.resource_analytics.total_spawned == pytest.approx(200)


def test_simulation_records_resource_analytics_snapshot():
    simulation = Simulation()

    simulation.add_resource(Resource(Vector2D(100, 100), quantity=50))

    # Prevent automatic spawning during this snapshot test.
    simulation.resource_spawner.spawn_interval = 1000

    simulation.update(5.0)

    snapshot = simulation.record_resource_analytics()

    assert snapshot.simulation_time == pytest.approx(5)
    assert snapshot.resource_count == 1
    assert snapshot.current_resource_quantity == pytest.approx(60)
    assert len(simulation.resource_analytics.history) == 1
