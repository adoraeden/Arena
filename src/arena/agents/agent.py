from dataclasses import dataclass

from arena.core.vector import Vector2D


@dataclass
class Agent:
    """Represent an entity that can move and collect resources."""

    position: Vector2D
    velocity: Vector2D
    radius: int = 8
    resources_collected: float = 0.0

    def __post_init__(self) -> None:
        """Validate the agent's physical properties."""
        if self.radius <= 0:
            raise ValueError("Agent radius must be greater than zero.")

        if self.resources_collected < 0:
            raise ValueError("Collected resources cannot be negative.")

    def update(self, delta_time: float) -> None:
        """Update the agent's position based on elapsed time."""
        if delta_time < 0:
            raise ValueError("Delta time cannot be negative.")

        displacement = self.velocity * delta_time
        self.position = self.position + displacement

    def receive_resources(self, amount: float) -> None:
        """Add collected resources to the agent's total."""
        if amount < 0:
            raise ValueError("Collected amount cannot be negative.")

        self.resources_collected += amount
