from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.simulation.engine import Simulation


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
