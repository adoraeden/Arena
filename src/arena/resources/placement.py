import random
from dataclasses import dataclass, field

from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.world import WorldBounds


@dataclass
class ResourcePlacer:
    """Generate reproducible, non-overlapping resource placements."""

    world: WorldBounds
    seed: int = 42
    max_attempts_per_resource: int = 1000
    _random: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize an independent random-number generator."""
        if self.max_attempts_per_resource <= 0:
            raise ValueError("Maximum placement attempts must be positive.")

        self._random = random.Random(self.seed)

    def create_resources(
        self,
        count: int,
        quantity: float = 100.0,
        radius: int = 10,
        existing_resources: list[Resource] | None = None,
        occupied_positions: list[tuple[Vector2D, float]] | None = None,
    ) -> list[Resource]:
        """Create resources at random, non-overlapping positions."""
        if count < 0:
            raise ValueError("Resource count cannot be negative.")

        if radius <= 0:
            raise ValueError("Resource radius must be greater than zero.")

        if radius * 2 > self.world.width or radius * 2 > self.world.height:
            raise ValueError("Resources cannot fit inside the world.")

        resources: list[Resource] = []
        existing_resources = existing_resources or []
        occupied_positions = occupied_positions or []

        occupied = [
            (resource.position, resource.radius) for resource in existing_resources
        ] + occupied_positions

        for _ in range(count):
            for _ in range(self.max_attempts_per_resource):
                position = Vector2D(
                    x=self._random.uniform(radius, self.world.width - radius),
                    y=self._random.uniform(radius, self.world.height - radius),
                )

                candidate = Resource(
                    position=position,
                    quantity=quantity,
                    radius=radius,
                )

                all_occupied = occupied + [
                    (resource.position, resource.radius) for resource in resources
                ]

                if all(
                    position.distance_to(existing_position) >= radius + existing_radius
                    for existing_position, existing_radius in all_occupied
                ):
                    resources.append(candidate)
                    break
            else:
                raise ValueError(
                    "Could not place all resources without overlapping. "
                    "Try a larger world or fewer resources."
                )

        return resources
