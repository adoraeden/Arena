
import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop


def create_simulation():
    simulation = Simulation()
    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(2, 0),
    )
    simulation.add_agent(agent)
    return simulation, agent


def test_loop_does_not_update_before_fixed_step():
    simulation, agent = create_simulation()
    loop = SimulationLoop(simulation, fixed_delta_time=0.02)

    updates = loop.advance(0.01)

    assert updates == 0
    assert agent.position == Vector2D(100, 100)


def test_loop_performs_one_fixed_update():
    simulation, agent = create_simulation()
    loop = SimulationLoop(simulation, fixed_delta_time=0.02)

    updates = loop.advance(0.02)

    assert updates == 1
    assert agent.position.x == pytest.approx(100.04)


def test_loop_performs_multiple_updates():
    simulation, agent = create_simulation()
    loop = SimulationLoop(simulation, fixed_delta_time=0.02)

    updates = loop.advance(0.05)

    assert updates == 2
    assert agent.position.x == pytest.approx(100.08)


def test_loop_preserves_remaining_time():
    simulation, agent = create_simulation()
    loop = SimulationLoop(simulation, fixed_delta_time=0.02)

    loop.advance(0.05)

    assert loop.accumulator == pytest.approx(0.01)

    updates = loop.advance(0.01)

    assert updates == 1
    assert loop.accumulator == pytest.approx(0.0)


def test_loop_rejects_negative_elapsed_time():
    simulation, agent = create_simulation()
    loop = SimulationLoop(simulation, fixed_delta_time=0.02)

    with pytest.raises(ValueError):
        loop.advance(-0.01)

    assert agent.position == Vector2D(100, 100)
    assert loop.accumulator == 0.0


def test_loop_rejects_zero_fixed_delta_time():
    simulation = Simulation()

    with pytest.raises(ValueError):
        SimulationLoop(simulation, fixed_delta_time=0.0)


def test_loop_rejects_negative_fixed_delta_time():
    simulation = Simulation()

    with pytest.raises(ValueError):
        SimulationLoop(simulation, fixed_delta_time=-0.02)
