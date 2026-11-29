
from __future__ import annotations

from dataclasses import dataclass
from math import hypot


@dataclass(frozen=True)
class Vector2D:
    """Represent a two-dimensional position or vector."""

    x: float
    y: float

    def __add__(self, other: Vector2D) -> Vector2D:
        """Add two vectors."""
        return Vector2D(
            self.x + other.x,
            self.y + other.y,
        )

    def __sub__(self, other: Vector2D) -> Vector2D:
        """Subtract another vector."""
        return Vector2D(
            self.x - other.x,
            self.y - other.y,
        )

    def __mul__(self, scalar: float) -> Vector2D:
        """Scale a vector by a number."""
        return Vector2D(
            self.x * scalar,
            self.y * scalar,
        )

    def __rmul__(self, scalar: float) -> Vector2D:
        """Allow scalar multiplication in either order."""
        return self * scalar

    def magnitude(self) -> float:
        """Calculate the length of the vector."""
        return hypot(self.x, self.y)


    def normalized(self) -> Vector2D:
        """Return a unit vector pointing in the same direction."""
        length = self.magnitude()

        if length == 0:
            raise ValueError("Cannot normalize a zero vector.")

        return Vector2D(
            self.x / length,
            self.y / length,
        )

    def distance_to(self, other: Vector2D) -> float:
        """Calculate the distance to another position."""
        return (other - self).magnitude()
