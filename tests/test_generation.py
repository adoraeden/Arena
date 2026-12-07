from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.resources.spawner import ResourceSpawner
from arena.simulation.engine import Simulation
from arena.simulation.world import WorldBounds


def create_agent() -> Agent:
    return Agent(
        position=Vector2D(10, 10),
        velocity=Vector2D(0, 0),
        resources_collected=10,
        survival_time=5,
    )


def test_simulation_starts_at_generation_one() -> None:
    simulation = Simulation()

    assert simulation.generation_manager.generation_number == 1


def test_simulation_records_population_statistics() -> None:
    simulation = Simulation()
    simulation.add_agent(create_agent())

    snapshot = simulation.record_generation_statistics()

    assert snapshot.generation_number == 1
    assert snapshot.total_agents == 1
    assert len(simulation.generation_manager.history) == 1


def test_simulation_can_advance_generation() -> None:
    simulation = Simulation()

    result = simulation.advance_generation()

    assert result == 2
    assert simulation.generation_manager.generation_number == 2


def test_simulation_advancement_preserves_population() -> None:
    simulation = Simulation()
    agent = create_agent()
    simulation.add_agent(agent)

    simulation.advance_generation()

    assert len(simulation.agents) == 1
    assert simulation.agents[0] is agent



def test_generation_statistics_include_dead_agents() -> None:
    simulation = Simulation()

    living = create_agent()
    dead = create_agent()

    dead.consume_energy(100.0)

    simulation.add_agent(living)
    simulation.add_agent(dead)

    snapshot = simulation.record_generation_statistics()

    assert snapshot.generation_average_fitness == 15.0
    assert snapshot.generation_best_fitness == 15.0


def test_generation_fitness_differs_from_living_population_fitness() -> None:
    simulation = Simulation()

    living = create_agent()
    dead = create_agent()

    living.receive_resources(20.0)
    dead.receive_resources(80.0)
    dead.consume_energy(100.0)

    simulation.add_agent(living)
    simulation.add_agent(dead)

    snapshot = simulation.record_generation_statistics()

    assert snapshot.average_fitness == 35.0
    assert snapshot.best_fitness == 35.0
    assert snapshot.generation_average_fitness == 65.0
    assert snapshot.generation_best_fitness == 95.0


def test_empty_generation_has_zero_fitness() -> None:
    simulation = Simulation()

    snapshot = simulation.record_generation_statistics()

    assert snapshot.generation_average_fitness == 0.0
    assert snapshot.generation_best_fitness == 0.0


def test_generation_cycle_records_statistics_before_reproduction() -> None:
    simulation = Simulation()
    simulation.add_agent(create_agent())
    simulation.add_agent(create_agent())

    snapshot, offspring = simulation.run_generation_cycle()

    # Statistics describe the population before offspring are added.
    assert snapshot.generation_number == 1
    assert snapshot.total_agents == 2

    # Successful offspring are registered in the simulation.
    assert len(offspring) == 1
    assert offspring[0] in simulation.agents
    assert len(simulation.agents) == 3

    # The simulation moves to the next generation.
    assert simulation.generation_manager.generation_number == 2


def test_empty_generation_cycle_advances_without_offspring() -> None:
    simulation = Simulation()

    snapshot, offspring = simulation.run_generation_cycle()

    assert snapshot.generation_number == 1
    assert snapshot.total_agents == 0
    assert offspring == []
    assert simulation.generation_manager.generation_number == 2


def test_next_generation_cycle_includes_previous_offspring() -> None:
    simulation = Simulation()
    simulation.add_agent(create_agent())
    simulation.add_agent(create_agent())

    _, first_offspring = simulation.run_generation_cycle()

    second_snapshot, _ = simulation.run_generation_cycle()

    assert len(first_offspring) == 1
    assert second_snapshot.generation_number == 2
    assert second_snapshot.total_agents == 3


def test_simulations_with_same_seed_create_same_resource_positions() -> None:
    first = Simulation(seed=42)
    second = Simulation(seed=42)

    first.update(5.0)
    second.update(5.0)

    first_positions = [resource.position for resource in first.resources]
    second_positions = [resource.position for resource in second.resources]

    assert first_positions == second_positions


def test_different_simulation_seeds_create_different_resource_positions() -> None:
    first = Simulation(seed=42)
    second = Simulation(seed=100)

    first.update(5.0)
    second.update(5.0)

    first_positions = [resource.position for resource in first.resources]
    second_positions = [resource.position for resource in second.resources]

    assert first_positions != second_positions


def test_simulation_seed_does_not_override_custom_spawner() -> None:
    custom_spawner = ResourceSpawner(
        world=WorldBounds(),
        seed=123,
    )

    simulation = Simulation(
        seed=42,
        resource_spawner=custom_spawner,
    )

    assert simulation.resource_spawner is custom_spawner
    assert custom_spawner.seed == 123
