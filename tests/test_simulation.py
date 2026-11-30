
import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.simulation.engine import Simulation


def test_simulation_starts_empty():
    simulation = Simulation()

    assert simulation.agents == []
    assert simulation.elapsed_time == 0.0


def test_simulation_can_add_agents():
    simulation = Simulation()
    agent = Agent(Vector2D(100, 100), Vector2D(2, 1))

    simulation.add_agent(agent)

    assert len(simulation.agents) == 1
    assert simulation.agents[0] is agent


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
