
from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.simulation.engine import Simulation
from arena.simulation.world import WorldBounds


def test_simulation_resolves_agent_boundary_collision():
    simulation = Simulation()

    agent = Agent(
        position=Vector2D(990, 200),
        velocity=Vector2D(40, 0),
    )

    simulation.add_agent(agent)
    simulation.update(0.1)

    assert agent.position.x == 992
    assert agent.velocity.x == -40


def test_simulation_uses_custom_world():
    simulation = Simulation(
        world=WorldBounds(width=500, height=400)
    )

    agent = Agent(
        position=Vector2D(490, 200),
        velocity=Vector2D(40, 0),
    )

    simulation.add_agent(agent)
    simulation.update(0.1)

    assert agent.position.x == 492
    assert agent.velocity.x == -40


def test_simulation_does_not_change_velocity_without_collision():
    simulation = Simulation()

    agent = Agent(
        position=Vector2D(200, 200),
        velocity=Vector2D(40, 20),
    )

    simulation.add_agent(agent)
    simulation.update(0.1)

    assert agent.velocity == Vector2D(40, 20)
