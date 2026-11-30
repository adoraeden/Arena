import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D


def test_agent_moves_based_on_velocity():
    agent = Agent(Vector2D(10, 20), Vector2D(3, 2))

    agent.update(2.0)

    assert agent.position == Vector2D(16, 24)


def test_agent_position_does_not_change_with_zero_delta_time():
    agent = Agent(Vector2D(10, 20), Vector2D(3, 2))

    agent.update(0.0)

    assert agent.position == Vector2D(10, 20)


def test_agent_does_not_move_with_zero_velocity():
    agent = Agent(Vector2D(10, 20), Vector2D(0, 0))

    agent.update(5.0)

    assert agent.position == Vector2D(10, 20)


def test_agent_rejects_negative_delta_time():
    agent = Agent(Vector2D(10, 20), Vector2D(3, 2))

    with pytest.raises(ValueError):
        agent.update(-1.0)


def test_agent_can_move_through_multiple_updates():
    agent = Agent(Vector2D(0, 0), Vector2D(2, 3))

    agent.update(1.0)
    agent.update(2.0)

    assert agent.position == Vector2D(6, 9)


def test_agent_has_default_radius():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))

    assert agent.radius == 8


def test_agent_accepts_custom_radius():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0), radius=12)

    assert agent.radius == 12


def test_agent_rejects_zero_radius():
    with pytest.raises(ValueError):
        Agent(Vector2D(100, 100), Vector2D(0, 0), radius=0)


def test_agent_rejects_negative_radius():
    with pytest.raises(ValueError):
        Agent(Vector2D(100, 100), Vector2D(0, 0), radius=-5)


def test_agent_starts_with_zero_collected_resources():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))

    assert agent.resources_collected == 0.0


def test_agent_can_receive_resources():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))

    agent.receive_resources(25)

    assert agent.resources_collected == 25


def test_agent_accumulates_resources():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))

    agent.receive_resources(10)
    agent.receive_resources(15)

    assert agent.resources_collected == 25


def test_agent_rejects_negative_initial_resources():
    with pytest.raises(ValueError):
        Agent(
            Vector2D(100, 100),
            Vector2D(0, 0),
            resources_collected=-1,
        )


def test_agent_rejects_negative_received_resources():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))

    with pytest.raises(ValueError):
        agent.receive_resources(-5)


# Energy system tests


def test_agent_starts_with_full_energy():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))

    assert agent.energy == 100.0
    assert agent.max_energy == 100.0


def test_agent_accepts_custom_energy():
    agent = Agent(
        Vector2D(100, 100),
        Vector2D(0, 0),
        energy=60,
        max_energy=150,
    )

    assert agent.energy == 60
    assert agent.max_energy == 150


def test_agent_rejects_zero_maximum_energy():
    with pytest.raises(ValueError):
        Agent(
            Vector2D(100, 100),
            Vector2D(0, 0),
            max_energy=0,
        )


def test_agent_rejects_negative_maximum_energy():
    with pytest.raises(ValueError):
        Agent(
            Vector2D(100, 100),
            Vector2D(0, 0),
            max_energy=-10,
        )


def test_agent_rejects_negative_initial_energy():
    with pytest.raises(ValueError):
        Agent(
            Vector2D(100, 100),
            Vector2D(0, 0),
            energy=-1,
        )


def test_agent_rejects_energy_above_maximum():
    with pytest.raises(ValueError):
        Agent(
            Vector2D(100, 100),
            Vector2D(0, 0),
            energy=120,
            max_energy=100,
        )


def test_agent_can_consume_energy():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))

    consumed = agent.consume_energy(25)

    assert consumed == 25
    assert agent.energy == 75


def test_agent_can_consume_energy_multiple_times():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))

    agent.consume_energy(20)
    agent.consume_energy(30)

    assert agent.energy == 50


def test_agent_cannot_consume_more_energy_than_available():
    agent = Agent(
        Vector2D(100, 100),
        Vector2D(0, 0),
        energy=15,
    )

    consumed = agent.consume_energy(30)

    assert consumed == 15
    assert agent.energy == 0


def test_agent_can_restore_energy():
    agent = Agent(
        Vector2D(100, 100),
        Vector2D(0, 0),
        energy=40,
    )

    restored = agent.restore_energy(30)

    assert restored == 30
    assert agent.energy == 70


def test_agent_cannot_exceed_maximum_energy():
    agent = Agent(
        Vector2D(100, 100),
        Vector2D(0, 0),
        energy=80,
        max_energy=100,
    )

    restored = agent.restore_energy(50)

    assert restored == 20
    assert agent.energy == 100


def test_agent_can_restore_energy_after_consumption():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))

    agent.consume_energy(40)
    agent.restore_energy(20)

    assert agent.energy == 80


def test_agent_rejects_negative_energy_consumption():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))

    with pytest.raises(ValueError):
        agent.consume_energy(-5)


def test_agent_rejects_negative_energy_restoration():
    agent = Agent(Vector2D(100, 100), Vector2D(0, 0))

    with pytest.raises(ValueError):
        agent.restore_energy(-5)
