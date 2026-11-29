
from dataclasses import dataclass

from arena.core.vector import Vector2D


@dataclass
class Agent:
    """Represent an entity that can move through the simulation."""

    position: Vector2D
    velocity: Vector2D

    def update(self, delta_time: float) -> None:
        """Update the agent's position based on elapsed time."""
        if delta_time < 0:
            raise ValueError("Delta time cannot be negative.")

        displacement = self.velocity * delta_time
        self.position = self.position + displacement
