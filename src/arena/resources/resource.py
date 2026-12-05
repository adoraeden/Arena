from dataclasses import dataclass

from arena.core.vector import Vector2D


@dataclass
class Resource:
    """Represent a collectible resource in the simulation world."""

    position: Vector2D
    quantity: float = 100.0
    radius: int = 10
    max_quantity: float = 100.0
    regeneration_rate: float = 2.0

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

    def harvest(self, amount: float) -> float:
        """Remove and return up to the requested amount of resource."""
        if amount < 0:
            raise ValueError("Harvest amount cannot be negative.")

        harvested = min(amount, self.quantity)
        self.quantity -= harvested

        return harvested

    def regenerate(self, delta_time: float) -> float:
        """Restore resource quantity without exceeding maximum capacity."""
        if delta_time < 0:
            raise ValueError("Delta time cannot be negative.")

        amount = self.regeneration_rate * delta_time
        regenerated = min(amount, self.max_quantity - self.quantity)

        self.quantity += regenerated

        return regenerated
