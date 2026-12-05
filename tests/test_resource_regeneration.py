import pytest

from arena.core.vector import Vector2D
from arena.resources.resource import Resource, ResourceState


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


def test_resource_state_is_full_when_quantity_is_at_maximum():
    resource = create_resource(quantity=100, max_quantity=100)

    assert resource.state == ResourceState.FULL


def test_resource_state_is_available_when_partially_filled():
    resource = create_resource(quantity=50, max_quantity=100)

    assert resource.state == ResourceState.AVAILABLE


def test_resource_state_is_depleted_when_quantity_is_zero():
    resource = create_resource(quantity=0)

    assert resource.state == ResourceState.DEPLETED


def test_resource_state_changes_after_harvesting():
    resource = create_resource(quantity=10)

    resource.harvest(10)

    assert resource.state == ResourceState.DEPLETED


def test_resource_state_changes_after_regeneration():
    resource = create_resource(quantity=0)

    resource.regenerate(5)

    assert resource.state == ResourceState.AVAILABLE


def test_resource_tracks_time_spent_depleted():
    resource = create_resource(quantity=0, regeneration_rate=0)

    resource.regenerate(2.5)

    assert resource.time_since_depletion == pytest.approx(2.5)


def test_resource_does_not_track_time_while_available():
    resource = create_resource(quantity=50, regeneration_rate=2)

    resource.regenerate(3.0)

    assert resource.time_since_depletion == pytest.approx(0.0)


def test_depletion_timer_stops_after_resource_recovers():
    resource = create_resource(quantity=0, regeneration_rate=2)

    resource.regenerate(1.0)  # Restores 2 units
    assert resource.time_since_depletion == pytest.approx(0.0)

    resource.regenerate(3.0)  # Resource is already available
    assert resource.time_since_depletion == pytest.approx(0.0)


def test_resource_estimates_time_until_full_recovery():
    resource = create_resource(
        quantity=40,
        max_quantity=100,
        regeneration_rate=2,
    )

    assert resource.time_to_full_recovery == pytest.approx(30.0)


def test_resource_tracks_actual_regeneration_duration():
    resource = create_resource(
        quantity=0,
        max_quantity=10,
        regeneration_rate=2,
    )

    resource.regenerate(2.0)
    resource.regenerate(2.0)
    resource.regenerate(1.0)

    assert resource.last_regeneration_duration == pytest.approx(5.0)


def test_depletion_timer_does_not_increase_when_regeneration_begins():
    resource = Resource(
        position=Vector2D(0, 0),
        quantity=0,
        regeneration_rate=2,
    )

    resource.regenerate(1.0)

    assert resource.quantity == pytest.approx(2.0)
    assert resource.time_since_depletion == pytest.approx(0.0)


def test_regeneration_duration_stops_when_resource_becomes_full():
    resource = create_resource(
        quantity=8,
        max_quantity=10,
        regeneration_rate=2,
    )

    resource.regenerate(5.0)

    assert resource.quantity == pytest.approx(10.0)
    assert resource.last_regeneration_duration == pytest.approx(1.0)
