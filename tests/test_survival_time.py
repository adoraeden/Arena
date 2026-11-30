import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D


def create_agent() -> Agent:
    return Agent(
        position=Vector2D(10, 10),
        velocity=Vector2D(5, 0),
    )


def test_agent_starts_with_zero_survival_time() -> None:
    agent = create_agent()

    assert agent.survival_time == 0.0


def test_survival_time_increases_during_update() -> None:
    agent = create_agent()

    agent.update(2.0)

    assert agent.survival_time == 2.0


def test_survival_time_accumulates_across_updates() -> None:
    agent = create_agent()

    agent.update(2.0)
    agent.update(3.0)

    assert agent.survival_time == 5.0


def test_survival_time_does_not_increase_for_dead_agent() -> None:
    agent = create_agent()
    agent.consume_energy(100)

    agent.update(5.0)

    assert agent.survival_time == 0.0


def test_survival_time_includes_final_living_update() -> None:
    agent = create_agent()

    agent.update(2.0)
    agent.consume_energy(100)

    assert not agent.alive
    assert agent.survival_time == 2.0


def test_survival_time_rejects_negative_initial_value() -> None:
    with pytest.raises(ValueError):
        Agent(
            position=Vector2D(10, 10),
            velocity=Vector2D(0, 0),
            survival_time=-1.0,
        )


def test_survival_time_does_not_change_with_zero_delta() -> None:
    agent = create_agent()

    agent.update(0.0)

    assert agent.survival_time == 0.0


def test_dead_agent_keeps_recorded_survival_time() -> None:
    agent = create_agent()
    agent.update(5.0)
    agent.consume_energy(100)

    agent.update(10.0)

    assert agent.survival_time == 5.0
