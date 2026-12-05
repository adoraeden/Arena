from dataclasses import dataclass
from enum import Enum

from arena.core.vector import Vector2D


class ResourceState(Enum):
    """Represent the current availability state of a resource."""

    FULL = "full"
    AVAILABLE = "available"
    DEPLETED = "depleted"


@dataclass
class Resource:
    """Represent a collectible resource in the simulation world."""

    position: Vector2D
    quantity: float = 100.0
    radius: int = 10
    max_quantity: float = 100.0
    regeneration_rate: float = 2.0
    time_since_depletion: float = 0.0
    regeneration_elapsed: float = 0.0
    last_regeneration_duration: float | None = None

    def __post_init__(self) -> None:
        """Validate the resource configuration."""
        if self.quantity < 0:
            raise ValueError("Resource quantity cannot be negative.")

        if self.max_quantity <= 0:
            raise ValueError("Maximum quantity must be greater than zero.")

        if self.quantity > self.max_quantity:
            raise ValueError("Resource quantity cannot exceed maximum quantity.")

        if self.regeneration_rate < 0:
            raise ValueError("Regeneration rate cannot be negative.")

        if self.radius <= 0:
            raise ValueError("Resource radius must be greater than zero.")

    @property
    def state(self) -> ResourceState:
        """Return the current resource availability state."""
        if self.quantity == 0:
            return ResourceState.DEPLETED

        if self.quantity == self.max_quantity:
            return ResourceState.FULL

        return ResourceState.AVAILABLE

    @property
    def time_to_full_recovery(self) -> float | None:
        """Estimate the time needed to reach maximum quantity."""
        if self.quantity >= self.max_quantity:
            return 0.0

        if self.regeneration_rate == 0:
            return None

        remaining_quantity = self.max_quantity - self.quantity

        return remaining_quantity / self.regeneration_rate

    def harvest(self, amount: float) -> float:
        """Remove and return up to the requested amount of resource."""
        if amount < 0:
            raise ValueError("Harvest amount cannot be negative.")

        harvested = min(amount, self.quantity)
        self.quantity -= harvested

        return harvested

    def regenerate(self, delta_time: float) -> float:
        """Restore resource quantity and track recovery duration."""
        if delta_time < 0:
            raise ValueError("Delta time cannot be negative.")

        if self.quantity == 0 and self.regeneration_rate == 0:
            self.time_since_depletion += delta_time
            return 0.0

        if self.quantity >= self.max_quantity:
            return 0.0

        if self.regeneration_rate == 0:
            return 0.0

        remaining_quantity = self.max_quantity - self.quantity

        time_needed = remaining_quantity / self.regeneration_rate
        actual_regeneration_time = min(delta_time, time_needed)

        self.regeneration_elapsed += actual_regeneration_time

        regenerated = min(
            self.regeneration_rate * delta_time,
            remaining_quantity,
        )

        self.quantity += regenerated

        if self.quantity >= self.max_quantity:
            self.last_regeneration_duration = self.regeneration_elapsed
            self.regeneration_elapsed = 0.0

        return regenerated
