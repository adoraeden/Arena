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
