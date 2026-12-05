import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.resources.spawner import ResourceSpawner
from arena.simulation.world import WorldBounds


def create_spawner(**kwargs):
    settings = {
        "world": WorldBounds(width=500, height=500),
        "spawn_interval": 5.0,
        "resources_per_spawn": 2,
        "max_active_resources": 10,
        "seed": 42,
    }
    settings.update(kwargs)
    return ResourceSpawner(**settings)


def test_spawner_does_not_spawn_before_interval():
    spawner = create_spawner()

    spawned = spawner.update(4.0, [], [])

    assert spawned == []


def test_spawner_creates_resources_at_interval():
    spawner = create_spawner()

    spawned = spawner.update(5.0, [], [])

    assert len(spawned) == 2


def test_spawner_respects_active_resource_limit():
    spawner = create_spawner(max_active_resources=3)

    existing = [
        Resource(Vector2D(50, 50)),
        Resource(Vector2D(150, 150)),
    ]

    spawned = spawner.update(5.0, existing, [])

    assert len(spawned) == 1


def test_depleted_resources_do_not_count_toward_limit():
    spawner = create_spawner(max_active_resources=2)

    existing = [
        Resource(Vector2D(50, 50), quantity=0),
    ]

    spawned = spawner.update(5.0, existing, [])

    assert len(spawned) == 2


def test_spawner_avoids_living_agents():
    spawner = create_spawner(resources_per_spawn=1)

    agents = [
        Agent(
            position=Vector2D(250, 250),
            velocity=Vector2D(0, 0),
        )
    ]

    spawned = spawner.update(5.0, [], agents)

    assert len(spawned) == 1

    distance = spawned[0].position.distance_to(agents[0].position)

    assert distance >= spawned[0].radius + agents[0].radius


def test_spawner_rejects_negative_delta_time():
    spawner = create_spawner()

    with pytest.raises(ValueError, match="Delta time"):
        spawner.update(-1.0, [], [])


def test_spawner_rejects_invalid_interval():
    with pytest.raises(ValueError, match="Spawn interval"):
        create_spawner(spawn_interval=0)


def test_spawner_is_reproducible():
    first = create_spawner(seed=42)
    second = create_spawner(seed=42)

    first_spawn = first.update(5.0, [], [])
    second_spawn = second.update(5.0, [], [])

    first_positions = [resource.position for resource in first_spawn]
    second_positions = [resource.position for resource in second_spawn]

    assert first_positions == second_positions
