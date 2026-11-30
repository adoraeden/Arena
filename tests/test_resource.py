import pytest

from arena.core.vector import Vector2D
from arena.resources.resource import Resource


def test_resource_has_default_properties():
    resource = Resource(Vector2D(100, 100))

    assert resource.quantity == 100.0
    assert resource.radius == 10


def test_resource_accepts_custom_properties():
    resource = Resource(
        position=Vector2D(200, 300),
        quantity=50.0,
        radius=15,
    )

    assert resource.quantity == 50.0
    assert resource.radius == 15


def test_resource_rejects_negative_quantity():
    with pytest.raises(ValueError):
        Resource(Vector2D(100, 100), quantity=-1)


def test_resource_rejects_zero_radius():
    with pytest.raises(ValueError):
        Resource(Vector2D(100, 100), radius=0)


def test_resource_rejects_negative_radius():
    with pytest.raises(ValueError):
        Resource(Vector2D(100, 100), radius=-5)


def test_resource_harvest_reduces_quantity():
    resource = Resource(Vector2D(100, 100), quantity=100)

    harvested = resource.harvest(30)

    assert harvested == 30
    assert resource.quantity == 70


def test_resource_harvest_cannot_exceed_available_quantity():
    resource = Resource(Vector2D(100, 100), quantity=20)

    harvested = resource.harvest(50)

    assert harvested == 20
    assert resource.quantity == 0


def test_depleted_resource_returns_zero():
    resource = Resource(Vector2D(100, 100), quantity=0)

    harvested = resource.harvest(10)

    assert harvested == 0
    assert resource.quantity == 0


def test_resource_rejects_negative_harvest():
    resource = Resource(Vector2D(100, 100))

    with pytest.raises(ValueError):
        resource.harvest(-5)
