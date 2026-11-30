
import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.simulation.world import WorldBounds


def create_agent(x, y, vx, vy, radius=8):
    return Agent(
        position=Vector2D(x, y),
        velocity=Vector2D(vx, vy),
        radius=radius,
    )


def test_world_has_default_dimensions():
    world = WorldBounds()

    assert world.width == 1000
    assert world.height == 700


def test_world_rejects_non_positive_dimensions():
    with pytest.raises(ValueError):
        WorldBounds(width=0, height=700)


def test_agent_bounces_off_left_wall():
    world = WorldBounds()
    agent = create_agent(3, 100, -40, 0)

    world.resolve(agent)

    assert agent.position.x == 8
    assert agent.velocity.x == 40


def test_agent_bounces_off_right_wall():
    world = WorldBounds()
    agent = create_agent(997, 100, 40, 0)

    world.resolve(agent)

    assert agent.position.x == 992
    assert agent.velocity.x == -40


def test_agent_bounces_off_top_wall():
    world = WorldBounds()
    agent = create_agent(100, 3, 0, -20)

    world.resolve(agent)

    assert agent.position.y == 8
    assert agent.velocity.y == 20


def test_agent_bounces_off_bottom_wall():
    world = WorldBounds()
    agent = create_agent(100, 697, 0, 30)

    world.resolve(agent)

    assert agent.position.y == 692
    assert agent.velocity.y == -30


def test_agent_bounces_off_corner():
    world = WorldBounds()
    agent = create_agent(3, 3, -40, -20)

    world.resolve(agent)

    assert agent.position == Vector2D(8, 8)
    assert agent.velocity == Vector2D(40, 20)


def test_agent_moving_inward_is_not_reversed():
    world = WorldBounds()
    agent = create_agent(3, 100, 40, 0)

    world.resolve(agent)

    assert agent.position.x == 8
    assert agent.velocity.x == 40


def test_world_rejects_agent_that_is_too_large():
    world = WorldBounds()
    agent = create_agent(100, 100, 0, 0, radius=400)

    with pytest.raises(ValueError):
        world.resolve(agent)
