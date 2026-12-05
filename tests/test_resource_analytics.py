import pytest

from arena.analytics.resources import ResourceAnalytics
from arena.core.vector import Vector2D
from arena.resources.resource import Resource


def create_resource(quantity=100, regeneration_rate=2):
    return Resource(
        position=Vector2D(100, 100),
        quantity=quantity,
        regeneration_rate=regeneration_rate,
    )


def test_analytics_records_harvested_quantity():
    analytics = ResourceAnalytics()

    analytics.record_harvest(25)

    assert analytics.total_harvested == 25


def test_analytics_records_regenerated_quantity():
    analytics = ResourceAnalytics()

    analytics.record_regeneration(15)

    assert analytics.total_regenerated == 15


def test_analytics_records_spawned_quantity():
    analytics = ResourceAnalytics()

    analytics.record_spawn(200)

    assert analytics.total_spawned == 200


def test_analytics_rejects_negative_measurements():
    analytics = ResourceAnalytics()

    with pytest.raises(ValueError):
        analytics.record_harvest(-1)

    with pytest.raises(ValueError):
        analytics.record_regeneration(-1)

    with pytest.raises(ValueError):
        analytics.record_spawn(-1)


def test_snapshot_calculates_resource_flow_and_rates():
    analytics = ResourceAnalytics()

    analytics.record_harvest(40)
    analytics.record_regeneration(20)
    analytics.record_spawn(100)

    resources = [
        create_resource(quantity=100),
        create_resource(quantity=0),
        create_resource(quantity=50),
    ]

    snapshot = analytics.record_snapshot(10, resources)

    assert snapshot.total_harvested == 40
    assert snapshot.total_regenerated == 20
    assert snapshot.total_spawned == 100
    assert snapshot.net_resource_change == 80
    assert snapshot.consumption_rate == 4
    assert snapshot.regeneration_rate == 2
    assert snapshot.spawn_rate == 10
    assert snapshot.resource_count == 3
    assert snapshot.depleted_resource_count == 1
    assert snapshot.depletion_ratio == pytest.approx(1 / 3)
    assert snapshot.current_resource_quantity == 150


def test_empty_environment_has_zero_depletion_ratio():
    analytics = ResourceAnalytics()

    snapshot = analytics.record_snapshot(5, [])

    assert snapshot.resource_count == 0
    assert snapshot.depleted_resource_count == 0
    assert snapshot.depletion_ratio == 0
    assert snapshot.current_resource_quantity == 0


def test_zero_simulation_time_produces_zero_rates():
    analytics = ResourceAnalytics()

    analytics.record_harvest(10)
    analytics.record_regeneration(5)
    analytics.record_spawn(20)

    snapshot = analytics.record_snapshot(0, [])

    assert snapshot.consumption_rate == 0
    assert snapshot.regeneration_rate == 0
    assert snapshot.spawn_rate == 0


def test_snapshot_history_preserves_previous_measurements():
    analytics = ResourceAnalytics()

    first = analytics.record_snapshot(5, [create_resource(quantity=50)])

    analytics.record_harvest(10)

    second = analytics.record_snapshot(10, [create_resource(quantity=40)])

    assert len(analytics.history) == 2
    assert analytics.history[0] is first
    assert analytics.history[1] is second
    assert first.total_harvested == 0
    assert second.total_harvested == 10


def test_snapshot_rejects_negative_simulation_time():
    analytics = ResourceAnalytics()

    with pytest.raises(ValueError, match="Simulation time"):
        analytics.record_snapshot(-1, [])
