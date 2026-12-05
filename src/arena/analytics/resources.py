from collections.abc import Sequence
from dataclasses import dataclass, field

from arena.resources.resource import Resource, ResourceState


@dataclass(frozen=True)
class ResourceAnalyticsSnapshot:
    """Capture environmental resource measurements at one simulation time."""

    simulation_time: float
    total_harvested: float
    total_regenerated: float
    total_spawned: float
    net_resource_change: float
    consumption_rate: float
    regeneration_rate: float
    spawn_rate: float
    resource_count: int
    depleted_resource_count: int
    depletion_ratio: float
    current_resource_quantity: float


@dataclass
class ResourceAnalytics:
    """Accumulate resource activity and record environmental snapshots."""

    total_harvested: float = 0.0
    total_regenerated: float = 0.0
    total_spawned: float = 0.0
    history: list[ResourceAnalyticsSnapshot] = field(default_factory=list)

    def record_harvest(self, amount: float) -> None:
        """Record the actual quantity harvested."""
        if amount < 0:
            raise ValueError("Harvested amount cannot be negative.")

        self.total_harvested += amount

    def record_regeneration(self, amount: float) -> None:
        """Record the actual quantity regenerated."""
        if amount < 0:
            raise ValueError("Regenerated amount cannot be negative.")

        self.total_regenerated += amount

    def record_spawn(self, amount: float) -> None:
        """Record the quantity introduced by newly spawned resources."""
        if amount < 0:
            raise ValueError("Spawned amount cannot be negative.")

        self.total_spawned += amount

    def record_snapshot(
        self,
        simulation_time: float,
        resources: Sequence[Resource],
    ) -> ResourceAnalyticsSnapshot:
        """Capture current resource conditions and cumulative activity."""
        if simulation_time < 0:
            raise ValueError("Simulation time cannot be negative.")

        resource_count = len(resources)
        depleted_count = sum(
            resource.state == ResourceState.DEPLETED for resource in resources
        )
        current_quantity = sum(resource.quantity for resource in resources)

        depletion_ratio = depleted_count / resource_count if resource_count else 0.0

        consumption_rate = (
            self.total_harvested / simulation_time if simulation_time else 0.0
        )
        regeneration_rate = (
            self.total_regenerated / simulation_time if simulation_time else 0.0
        )
        spawn_rate = self.total_spawned / simulation_time if simulation_time else 0.0

        snapshot = ResourceAnalyticsSnapshot(
            simulation_time=simulation_time,
            total_harvested=self.total_harvested,
            total_regenerated=self.total_regenerated,
            total_spawned=self.total_spawned,
            net_resource_change=(
                self.total_regenerated + self.total_spawned - self.total_harvested
            ),
            consumption_rate=consumption_rate,
            regeneration_rate=regeneration_rate,
            spawn_rate=spawn_rate,
            resource_count=resource_count,
            depleted_resource_count=depleted_count,
            depletion_ratio=depletion_ratio,
            current_resource_quantity=current_quantity,
        )

        self.history.append(snapshot)
        return snapshot
