from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.world import WorldBounds


@dataclass(frozen=True)
class AgentPerception:
    """Store a numerical snapshot of an agent's surroundings."""

    energy_ratio: float

    resource_distance: float
    resource_direction_x: float
    resource_direction_y: float

    agent_distance: float
    agent_direction_x: float
    agent_direction_y: float

    left_boundary_distance: float
    right_boundary_distance: float
    top_boundary_distance: float
    bottom_boundary_distance: float

    def to_vector(self) -> tuple[float, ...]:
        """Return the 11 observations in a consistent neural-network order."""
        return (
            self.energy_ratio,
            self.resource_distance,
            self.resource_direction_x,
            self.resource_direction_y,
            self.agent_distance,
            self.agent_direction_x,
            self.agent_direction_y,
            self.left_boundary_distance,
            self.right_boundary_distance,
            self.top_boundary_distance,
            self.bottom_boundary_distance,
        )


class PerceptionSystem:
    """Convert an agent's environment into numerical observations."""

    def observe(
        self,
        agent: Agent,
        agents: Sequence[Agent],
        resources: Sequence[Resource],
        world: WorldBounds,
    ) -> AgentPerception:
        """Observe energy, nearby targets and world boundaries."""
        maximum_distance = hypot(world.width, world.height)

        energy_ratio = min(
            1.0,
            max(0.0, agent.energy / agent.max_energy),
        )

        resource_distance, resource_direction = self._nearest_target(
            agent.position,
            [resource.position for resource in resources if resource.quantity > 0],
            maximum_distance,
        )

        agent_distance, agent_direction = self._nearest_target(
            agent.position,
            [other.position for other in agents if other is not agent and other.alive],
            maximum_distance,
        )

        return AgentPerception(
            energy_ratio=energy_ratio,
            resource_distance=resource_distance,
            resource_direction_x=resource_direction.x,
            resource_direction_y=resource_direction.y,
            agent_distance=agent_distance,
            agent_direction_x=agent_direction.x,
            agent_direction_y=agent_direction.y,
            left_boundary_distance=self._normalize_distance(
                agent.position.x - agent.radius,
                world.width,
            ),
            right_boundary_distance=self._normalize_distance(
                world.width - agent.radius - agent.position.x,
                world.width,
            ),
            top_boundary_distance=self._normalize_distance(
                agent.position.y - agent.radius,
                world.height,
            ),
            bottom_boundary_distance=self._normalize_distance(
                world.height - agent.radius - agent.position.y,
                world.height,
            ),
        )

    @staticmethod
    def _nearest_target(
        origin: Vector2D,
        targets: Sequence[Vector2D],
        maximum_distance: float,
    ) -> tuple[float, Vector2D]:
        """Find the nearest target and return its normalized distance and direction."""
        nearest = min(
            targets,
            key=origin.distance_to,
            default=None,
        )

        if nearest is None:
            return 1.0, Vector2D(0.0, 0.0)

        direction = nearest - origin
        distance = direction.magnitude()

        if distance == 0:
            normalized_direction = Vector2D(0.0, 0.0)
        else:
            normalized_direction = direction.normalized()

        normalized_distance = min(
            1.0,
            distance / maximum_distance,
        )

        return normalized_distance, normalized_direction

    @staticmethod
    def _normalize_distance(distance: float, dimension: float) -> float:
        """Normalize a boundary distance to the range 0–1."""
        return min(1.0, max(0.0, distance / dimension))
