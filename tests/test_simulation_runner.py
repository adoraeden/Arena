import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop
from arena.simulation.runner import SimulationRunner


class FakeClock:
    """Provide controllable time for tests."""

    def __init__(self):
        self.current_time = 0.0

    def __call__(self):
        return self.current_time

    def advance(self, seconds):
        self.current_time += seconds


def create_runner(speed=1.0):
    simulation = Simulation()
    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(2, 0),
    )
    simulation.add_agent(agent)

    loop = SimulationLoop(
        simulation,
        fixed_delta_time=0.02,
    )

    clock = FakeClock()

    runner = SimulationRunner(
        simulation_loop=loop,
        speed_multiplier=speed,
        clock=clock,
    )

    return runner, clock, agent, simulation


def test_runner_starts_without_advancing_simulation():
    runner, _, agent, _ = create_runner()

    runner.start()

    assert agent.position == Vector2D(100, 100)


def test_runner_advances_simulation_using_real_time():
    runner, clock, agent, _ = create_runner()

    runner.start()
    clock.advance(0.02)

    updates = runner.tick()

    assert updates == 1
    assert agent.position.x == pytest.approx(100.04)


def test_runner_respects_speed_multiplier():
    runner, clock, agent, _ = create_runner(speed=3.0)

    runner.start()
    clock.advance(0.02)

    updates = runner.tick()

    assert updates == 3
    assert agent.position.x == pytest.approx(100.12)


def test_runner_can_change_speed():
    runner, clock, agent, _ = create_runner()

    runner.start()
    runner.set_speed(2.0)

    clock.advance(0.02)
    updates = runner.tick()

    assert updates == 2
    assert agent.position.x == pytest.approx(100.08)


def test_runner_rejects_zero_speed():
    runner, _, _, _ = create_runner()

    with pytest.raises(ValueError):
        runner.set_speed(0)


def test_runner_rejects_negative_speed():
    runner, _, _, _ = create_runner()

    with pytest.raises(ValueError):
        runner.set_speed(-1)


def test_runner_can_start_automatically_on_first_tick():
    runner, clock, agent, _ = create_runner()

    updates = runner.tick()

    assert updates == 0

    clock.advance(0.02)
    updates = runner.tick()

    assert updates == 1
    assert agent.position.x == pytest.approx(100.04)


def test_runner_rejects_clock_moving_backwards():
    runner, clock, agent, _ = create_runner()

    runner.start()
    clock.current_time = -1.0

    with pytest.raises(RuntimeError):
        runner.tick()

    assert agent.position == Vector2D(100, 100)


def test_runner_integrates_survival_energy_and_generation_statistics():
    runner, clock, agent, simulation = create_runner()

    runner.start()
    clock.advance(0.04)

    updates = runner.tick()

    assert updates == 2
    assert agent.survival_time == pytest.approx(0.04)
    assert agent.energy == pytest.approx(99.96)

    snapshot = simulation.record_generation_statistics()

    assert snapshot.generation_number == 1
    assert snapshot.total_agents == 1
    assert snapshot.living_agents == 1
    assert snapshot.dead_agents == 0
    assert snapshot.average_fitness == pytest.approx(0.04)
