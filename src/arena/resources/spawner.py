from dataclasses import dataclass, field

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.resources.placement import ResourcePlacer
from arena.resources.resource import Resource
from arena.simulation.world import WorldBounds


@dataclass
class ResourceSpawner:
    """Spawn resources periodically while respecting world occupancy."""

    world: WorldBounds
    spawn_interval: float = 5.0
    resources_per_spawn: int = 2
    max_active_resources: int = 10
    quantity: float = 100.0
    radius: int = 10
    seed: int = 42
    elapsed_since_spawn: float = 0.0
    placer: ResourcePlacer = field(init=False)

    def __post_init__(self) -> None:
        """Validate settings and initialize resource placement."""
        if self.spawn_interval <= 0:
            raise ValueError("Spawn interval must be greater than zero.")

        if self.resources_per_spawn <= 0:
            raise ValueError("Resources per spawn must be positive.")

        if self.max_active_resources < 0:
            raise ValueError("Maximum active resources cannot be negative.")

        if self.quantity <= 0:
            raise ValueError("Resource quantity must be greater than zero.")

        if self.radius <= 0:
            raise ValueError("Resource radius must be greater than zero.")

        if self.elapsed_since_spawn < 0:
            raise ValueError("Elapsed spawn time cannot be negative.")

        self.placer = ResourcePlacer(world=self.world, seed=self.seed)

    def update(
        self,
        delta_time: float,
        resources: list[Resource],
        agents: list[Agent],
    ) -> list[Resource]:
        """Advance the spawn timer and return newly created resources."""
        if delta_time < 0:
            raise ValueError("Delta time cannot be negative.")

        self.elapsed_since_spawn += delta_time
        spawned_resources: list[Resource] = []

        while self.elapsed_since_spawn >= self.spawn_interval:
            self.elapsed_since_spawn -= self.spawn_interval

            active_count = sum(
                1 for resource in resources + spawned_resources if resource.quantity > 0
            )

            available_slots = self.max_active_resources - active_count

            if available_slots <= 0:
                continue

            spawn_count = min(
                self.resources_per_spawn,
                available_slots,
            )

            occupied_agents = [
                (agent.position, agent.radius) for agent in agents if agent.alive
            ]

            try:
                new_resources = self.placer.create_resources(
                    count=spawn_count,
                    quantity=self.quantity,
                    radius=self.radius,
                    existing_resources=resources + spawned_resources,
                    occupied_positions=occupied_agents,
                )
            except ValueError:
                # No valid space is currently available.
                continue

            spawned_resources.extend(new_resources)

        return spawned_resources
