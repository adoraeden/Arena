
import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D


def test_agent_moves_based_on_velocity():
    agent = Agent(
        position=Vector2D(10, 20),
        velocity=Vector2D(3, 2),
    )

    agent.update(2.0)

    assert agent.position == Vector2D(16, 24)


def test_agent_position_does_not_change_with_zero_delta_time():
    agent = Agent(
        position=Vector2D(10, 20),
        velocity=Vector2D(3, 2),
    )

    agent.update(0.0)

    assert agent.position == Vector2D(10, 20)


def test_agent_does_not_move_with_zero_velocity():
    agent = Agent(
        position=Vector2D(10, 20),
        velocity=Vector2D(0, 0),
    )

    agent.update(5.0)

    assert agent.position == Vector2D(10, 20)


def test_agent_rejects_negative_delta_time():
    agent = Agent(
        position=Vector2D(10, 20),
        velocity=Vector2D(3, 2),
    )

    with pytest.raises(ValueError):
        agent.update(-1.0)


def test_agent_can_move_through_multiple_updates():
    agent = Agent(
        position=Vector2D(0, 0),
        velocity=Vector2D(2, 3),
    )

    agent.update(1.0)
    agent.update(2.0)

    assert agent.position == Vector2D(6, 9)



def test_agent_has_default_radius():
    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
    )

    assert agent.radius == 8


def test_agent_accepts_custom_radius():
    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        radius=12,
    )

    assert agent.radius == 12


def test_agent_rejects_zero_radius():
    import pytest

    with pytest.raises(ValueError):
        Agent(
            position=Vector2D(100, 100),
            velocity=Vector2D(0, 0),
            radius=0,
        )


def test_agent_rejects_negative_radius():
    import pytest

    with pytest.raises(ValueError):
        Agent(
            position=Vector2D(100, 100),
            velocity=Vector2D(0, 0),
            radius=-5,
        )
