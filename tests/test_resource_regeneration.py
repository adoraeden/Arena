import pytest

from arena.core.vector import Vector2D
from arena.resources.resource import Resource


def create_resource(**kwargs):
    return Resource(
        position=Vector2D(100, 100),
        **kwargs,
    )


def test_resource_regenerates_over_time():
    resource = create_resource(quantity=50)

    regenerated = resource.regenerate(5.0)

    assert regenerated == pytest.approx(10.0)
    assert resource.quantity == pytest.approx(60.0)


def test_depleted_resource_can_regenerate():
    resource = create_resource(quantity=0)

    resource.regenerate(5.0)

    assert resource.quantity == pytest.approx(10.0)


def test_resource_never_exceeds_maximum_quantity():
    resource = create_resource(
        quantity=95,
        max_quantity=100,
    )

    regenerated = resource.regenerate(5.0)

    assert regenerated == pytest.approx(5.0)
    assert resource.quantity == pytest.approx(100.0)


def test_fully_replenished_resource_does_not_regenerate():
    resource = create_resource(quantity=100)

    regenerated = resource.regenerate(5.0)

    assert regenerated == 0
    assert resource.quantity == 100


def test_resource_with_zero_regeneration_rate_stays_unchanged():
    resource = create_resource(
        quantity=50,
        regeneration_rate=0,
    )

    regenerated = resource.regenerate(5.0)

    assert regenerated == 0
    assert resource.quantity == 50


def test_resource_rejects_negative_regeneration_rate():
    with pytest.raises(ValueError, match="Regeneration rate"):
        create_resource(regeneration_rate=-1)


def test_resource_rejects_negative_delta_time():
    resource = create_resource()

    with pytest.raises(ValueError, match="Delta time"):
        resource.regenerate(-1.0)


def test_resource_rejects_quantity_above_capacity():
    with pytest.raises(ValueError, match="maximum quantity"):
        create_resource(quantity=120, max_quantity=100)


def test_resource_rejects_non_positive_maximum_quantity():
    with pytest.raises(ValueError, match="Maximum quantity"):
        create_resource(max_quantity=0)
