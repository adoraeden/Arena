from dataclasses import dataclass

from arena.core.vector import Vector2D


@dataclass
class Resource:
    """Represent a collectible resource in the simulation world."""

    position: Vector2D
    quantity: float = 100.0
    radius: int = 10

    def __post_init__(self) -> None:
        """Validate the resource configuration."""
        if self.quantity < 0:
            raise ValueError("Resource quantity cannot be negative.")

        if self.radius <= 0:
            raise ValueError("Resource radius must be greater than zero.")

    def harvest(self, amount: float) -> float:
        """Remove and return up to the requested amount of resource."""
        if amount < 0:
            raise ValueError("Harvest amount cannot be negative.")

        harvested = min(amount, self.quantity)
        self.quantity -= harvested

        return harvested
