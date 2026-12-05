import pytest

from arena.resources.placement import ResourcePlacer
from arena.simulation.world import WorldBounds


def test_resource_placement_is_reproducible():
    world = WorldBounds(width=800, height=600)

    first = ResourcePlacer(world=world, seed=42).create_resources(count=3)
    second = ResourcePlacer(world=world, seed=42).create_resources(count=3)

    first_positions = [resource.position for resource in first]
    second_positions = [resource.position for resource in second]

    assert first_positions == second_positions


def test_different_seeds_produce_different_layouts():
    world = WorldBounds(width=800, height=600)

    first = ResourcePlacer(world=world, seed=42).create_resources(count=3)
    second = ResourcePlacer(world=world, seed=99).create_resources(count=3)

    first_positions = [resource.position for resource in first]
    second_positions = [resource.position for resource in second]

    assert first_positions != second_positions


def test_resources_remain_inside_world_boundaries():
    world = WorldBounds(width=800, height=600)

    resources = ResourcePlacer(world=world, seed=42).create_resources(count=10)

    for resource in resources:
        assert resource.position.x >= resource.radius
        assert resource.position.x <= world.width - resource.radius
        assert resource.position.y >= resource.radius
        assert resource.position.y <= world.height - resource.radius


def test_resource_circles_do_not_overlap():
    world = WorldBounds(width=800, height=600)

    resources = ResourcePlacer(world=world, seed=42).create_resources(count=10)

    for index, first in enumerate(resources):
        for second in resources[index + 1 :]:
            distance = first.position.distance_to(second.position)
            minimum_distance = first.radius + second.radius

            assert distance >= minimum_distance


def test_resource_placer_creates_requested_number():
    world = WorldBounds(width=800, height=600)

    resources = ResourcePlacer(world=world, seed=42).create_resources(count=7)

    assert len(resources) == 7


def test_resource_placer_rejects_negative_resource_count():
    world = WorldBounds(width=800, height=600)
    placer = ResourcePlacer(world=world, seed=42)

    with pytest.raises(ValueError, match="count"):
        placer.create_resources(count=-1)


def test_resource_placer_rejects_impossible_placement():
    world = WorldBounds(width=20, height=20)
    placer = ResourcePlacer(world=world, seed=42)

    with pytest.raises(ValueError, match="place"):
        placer.create_resources(count=2, radius=10)
