from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.simulation.engine import Simulation


def create_agent(
    energy: float = 100.0,
    resources: float = 0.0,
    survival_time: float = 0.0,
) -> Agent:
    return Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        energy=energy,
        resources_collected=resources,
        survival_time=survival_time,
    )


def test_simulation_handles_empty_population() -> None:
    simulation = Simulation()

    snapshot = simulation.record_generation_statistics()

    assert snapshot.total_agents == 0
    assert snapshot.living_agents == 0
    assert snapshot.dead_agents == 0
    assert snapshot.average_fitness == 0.0
    assert snapshot.best_fitness == 0.0


def test_simulation_handles_all_dead_population() -> None:
    simulation = Simulation()

    simulation.add_agent(create_agent(energy=0))
    simulation.add_agent(create_agent(energy=0))

    snapshot = simulation.record_generation_statistics()

    assert snapshot.total_agents == 2
    assert snapshot.living_agents == 0
    assert snapshot.dead_agents == 2
    assert snapshot.average_fitness == 0.0
    assert snapshot.best_fitness == 0.0


def test_dead_agents_are_not_selected_for_reproduction() -> None:
    simulation = Simulation()

    living_agent = create_agent(resources=10)
    dead_agent = create_agent(
        energy=0,
        resources=1000,
        survival_time=1000,
    )

    simulation.add_agent(living_agent)
    simulation.add_agent(dead_agent)

    candidates = simulation.select_reproduction_candidates()

    assert dead_agent not in candidates
    assert living_agent in candidates


def test_population_survives_generation_advancement() -> None:
    simulation = Simulation()

    agent = create_agent(energy=80, resources=10)
    simulation.add_agent(agent)

    simulation.advance_generation()

    assert simulation.generation_manager.generation_number == 2
    assert len(simulation.agents) == 1
    assert agent.energy == 80
    assert agent.alive is True


def test_dead_agents_remain_in_population_history() -> None:
    simulation = Simulation()

    living_agent = create_agent()
    dead_agent = create_agent(energy=0)

    simulation.add_agent(living_agent)
    simulation.add_agent(dead_agent)

    snapshot = simulation.record_generation_statistics()

    assert snapshot.total_agents == 2
    assert snapshot.living_agents == 1
    assert snapshot.dead_agents == 1


def test_generation_history_preserves_previous_snapshot() -> None:
    simulation = Simulation()

    agent = create_agent(resources=10, survival_time=5)
    simulation.add_agent(agent)

    first_snapshot = simulation.record_generation_statistics()

    agent.resources_collected = 50
    agent.survival_time = 20

    simulation.advance_generation()
    second_snapshot = simulation.record_generation_statistics()

    assert first_snapshot.average_fitness == 15.0
    assert second_snapshot.average_fitness == 70.0
    assert len(simulation.generation_manager.history) == 2
