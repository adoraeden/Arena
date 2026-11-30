from dataclasses import dataclass

from arena.core.vector import Vector2D


@dataclass
class Agent:
    """Represent an entity that can move, collect resources and use energy."""

    position: Vector2D
    velocity: Vector2D
    radius: int = 8
    resources_collected: float = 0.0
    energy: float = 100.0
    max_energy: float = 100.0

    def __post_init__(self) -> None:
        """Validate the agent's physical and energy properties."""
        if self.radius <= 0:
            raise ValueError("Agent radius must be greater than zero.")

        if self.resources_collected < 0:
            raise ValueError("Collected resources cannot be negative.")

        if self.max_energy <= 0:
            raise ValueError("Maximum energy must be greater than zero.")

        if self.energy < 0:
            raise ValueError("Energy cannot be negative.")

        if self.energy > self.max_energy:
            raise ValueError("Energy cannot exceed maximum energy.")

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

    def consume_energy(self, amount: float) -> float:
        """Consume available energy and return the amount consumed."""
        if amount < 0:
            raise ValueError("Energy consumption cannot be negative.")

        consumed = min(amount, self.energy)
        self.energy -= consumed

        return consumed

    def restore_energy(self, amount: float) -> float:
        """Restore energy without exceeding the maximum."""
        if amount < 0:
            raise ValueError("Energy restoration cannot be negative.")

        restored = min(amount, self.max_energy - self.energy)
        self.energy += restored

        return restored
