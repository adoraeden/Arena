import random
from dataclasses import dataclass, field
from enum import Enum

from arena.agents.perception import AgentPerception
from arena.core.vector import Vector2D


class DecisionType(str, Enum):  # noqa: UP042
    """Represent the possible decisions an agent can make."""

    SEEK_RESOURCE = "seek_resource"
    AVOID_AGENT = "avoid_agent"
    AVOID_BOUNDARY = "avoid_boundary"
    IDLE = "idle"


@dataclass(frozen=True)
class AgentDecision:
    """Represent a selected action and its desired direction."""

    action: DecisionType
    direction: Vector2D


@dataclass
class RuleBasedPolicy:
    """Choose an agent's next behaviour using hand-written rules."""

    boundary_threshold: float = 0.1
    agent_avoidance_threshold: float = 0.1

    def __post_init__(self) -> None:
        """Validate decision thresholds."""
        if not 0 <= self.boundary_threshold <= 1:
            raise ValueError("Boundary threshold must be between 0 and 1.")

        if not 0 <= self.agent_avoidance_threshold <= 1:
            raise ValueError("Agent avoidance threshold must be between 0 and 1.")

    def decide(self, perception: AgentPerception) -> AgentDecision:
        """Select a behaviour using a priority-based decision policy."""

        # Priority 1: Avoid nearby world boundaries.
        boundary_direction = self._boundary_direction(perception)

        if boundary_direction is not None:
            return AgentDecision(
                action=DecisionType.AVOID_BOUNDARY,
                direction=boundary_direction,
            )

        # Priority 2: Avoid a nearby living agent.
        if perception.agent_distance <= self.agent_avoidance_threshold:
            agent_direction = Vector2D(
                perception.agent_direction_x,
                perception.agent_direction_y,
            )

            if agent_direction.magnitude() > 0:
                return AgentDecision(
                    action=DecisionType.AVOID_AGENT,
                    direction=agent_direction * -1,
                )

        # Priority 3: Move towards the nearest available resource.
        resource_direction = Vector2D(
            perception.resource_direction_x,
            perception.resource_direction_y,
        )

        if resource_direction.magnitude() > 0:
            return AgentDecision(
                action=DecisionType.SEEK_RESOURCE,
                direction=resource_direction,
            )

        # No useful direction is available.
        return AgentDecision(
            action=DecisionType.IDLE,
            direction=Vector2D(0.0, 0.0),
        )

    def _boundary_direction(
        self,
        perception: AgentPerception,
    ) -> Vector2D | None:
        """Calculate an inward direction when the agent is near an edge."""
        x_direction = 0.0
        y_direction = 0.0

        if perception.left_boundary_distance <= self.boundary_threshold:
            x_direction += 1.0

        if perception.right_boundary_distance <= self.boundary_threshold:
            x_direction -= 1.0

        if perception.top_boundary_distance <= self.boundary_threshold:
            y_direction += 1.0

        if perception.bottom_boundary_distance <= self.boundary_threshold:
            y_direction -= 1.0

        direction = Vector2D(x_direction, y_direction)

        if direction.magnitude() == 0:
            return None

        return direction.normalized()

        if direction.magnitude() == 0:
            return None

        return direction.normalized()


@dataclass
class RandomPolicy:
    """Choose randomly from actions available in the current situation."""

    seed: int | None = None
    rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize the random generator."""
        self.rng = random.Random(self.seed)

    def decide(self, perception: AgentPerception) -> AgentDecision:
        """Choose a random action that has a valid direction."""
        available_actions = [DecisionType.IDLE]

        resource_direction = Vector2D(
            perception.resource_direction_x,
            perception.resource_direction_y,
        )

        if resource_direction.magnitude() > 0:
            available_actions.append(DecisionType.SEEK_RESOURCE)

        agent_direction = Vector2D(
            perception.agent_direction_x,
            perception.agent_direction_y,
        )

        if (
            perception.agent_distance <= 0.1
            and agent_direction.magnitude() > 0
        ):
            available_actions.append(DecisionType.AVOID_AGENT)

        boundary_x = 0.0
        boundary_y = 0.0

        if perception.left_boundary_distance <= 0.1:
            boundary_x += 1.0

        if perception.right_boundary_distance <= 0.1:
            boundary_x -= 1.0

        if perception.top_boundary_distance <= 0.1:
            boundary_y += 1.0

        if perception.bottom_boundary_distance <= 0.1:
            boundary_y -= 1.0

        boundary_direction = Vector2D(boundary_x, boundary_y)

        if boundary_direction.magnitude() > 0:
            available_actions.append(DecisionType.AVOID_BOUNDARY)
            boundary_direction = boundary_direction.normalized()

        action = self.rng.choice(available_actions)

        if action == DecisionType.SEEK_RESOURCE:
            direction = resource_direction
        elif action == DecisionType.AVOID_AGENT:
            direction = agent_direction * -1
        elif action == DecisionType.AVOID_BOUNDARY:
            direction = boundary_direction
        else:
            direction = Vector2D(0.0, 0.0)

        return AgentDecision(
            action=action,
            direction=direction,
        )


# Backward compatibility for existing ARENA code.
DecisionSystem = RuleBasedPolicy
