import pytest

from arena.agents.agent import Agent
from arena.agents.perception import PerceptionSystem
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation
from arena.simulation.world import WorldBounds


def create_agent(
    x: float = 100,
    y: float = 100,
    energy: float = 100,
    radius: int = 8,
) -> Agent:
    return Agent(
        position=Vector2D(x, y),
        velocity=Vector2D(0, 0),
        energy=energy,
        radius=radius,
    )


def test_perception_reports_normalized_energy() -> None:
    agent = create_agent(energy=40)
    perception = PerceptionSystem().observe(agent, [agent], [], WorldBounds())

    assert perception.energy_ratio == pytest.approx(0.4)


def test_perception_finds_nearest_resource() -> None:
    agent = create_agent()

    far_resource = Resource(position=Vector2D(160, 100))
    near_resource = Resource(position=Vector2D(130, 140))

    perception = PerceptionSystem().observe(
        agent,
        [agent],
        [far_resource, near_resource],
        WorldBounds(),
    )

    assert perception.resource_distance == pytest.approx(50 / (1000**2 + 700**2) ** 0.5)
    assert perception.resource_direction_x == pytest.approx(0.6)
    assert perception.resource_direction_y == pytest.approx(0.8)


def test_perception_ignores_depleted_resources() -> None:
    agent = create_agent()
    depleted_resource = Resource(
        position=Vector2D(110, 100),
        quantity=0,
    )

    perception = PerceptionSystem().observe(
        agent,
        [agent],
        [depleted_resource],
        WorldBounds(),
    )

    assert perception.resource_distance == 1.0
    assert perception.resource_direction_x == 0.0
    assert perception.resource_direction_y == 0.0


def test_perception_finds_nearest_living_agent() -> None:
    observer = create_agent()

    dead_agent = create_agent(x=101, energy=0)
    near_agent = create_agent(x=130, y=140)
    far_agent = create_agent(x=160)

    perception = PerceptionSystem().observe(
        observer,
        [observer, dead_agent, near_agent, far_agent],
        [],
        WorldBounds(),
    )

    assert perception.agent_distance == pytest.approx(50 / (1000**2 + 700**2) ** 0.5)
    assert perception.agent_direction_x == pytest.approx(0.6)
    assert perception.agent_direction_y == pytest.approx(0.8)


def test_perception_ignores_itself() -> None:
    agent = create_agent()

    perception = PerceptionSystem().observe(
        agent,
        [agent],
        [],
        WorldBounds(),
    )

    assert perception.agent_distance == 1.0
    assert perception.agent_direction_x == 0.0
    assert perception.agent_direction_y == 0.0


def test_perception_reports_normalized_boundary_distances() -> None:
    agent = create_agent(x=108, y=78, radius=8)

    perception = PerceptionSystem().observe(
        agent,
        [agent],
        [],
        WorldBounds(),
    )

    assert perception.left_boundary_distance == pytest.approx(0.1)
    assert perception.right_boundary_distance == pytest.approx(0.884)
    assert perception.top_boundary_distance == pytest.approx(0.1)
    assert perception.bottom_boundary_distance == pytest.approx(614 / 700)


def test_perception_vector_contains_eleven_ordered_inputs() -> None:
    agent = create_agent(energy=50)

    perception = PerceptionSystem().observe(
        agent,
        [agent],
        [],
        WorldBounds(),
    )

    inputs = perception.to_vector()

    assert len(inputs) == 11
    assert inputs[0] == pytest.approx(0.5)
    assert inputs[1] == 1.0
    assert inputs[4] == 1.0


def test_perception_does_not_modify_simulation() -> None:
    simulation = Simulation()
    agent = create_agent()
    resource = Resource(position=Vector2D(110, 100))

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    original_position = agent.position
    original_quantity = resource.quantity

    simulation.observe_agent(agent)

    assert agent.position == original_position
    assert resource.quantity == original_quantity


def test_simulation_can_observe_its_agent() -> None:
    simulation = Simulation()
    agent = create_agent(energy=75)
    simulation.add_agent(agent)

    observation = simulation.observe_agent(agent)

    assert observation.energy_ratio == pytest.approx(0.75)


def test_simulation_rejects_agent_from_another_simulation() -> None:
    simulation = Simulation()
    foreign_agent = create_agent()

    with pytest.raises(ValueError, match="Agent must belong"):
        simulation.observe_agent(foreign_agent)
