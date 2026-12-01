from dataclasses import dataclass

from arena.agents.agent import Agent
from arena.agents.decision import AgentDecision, DecisionType
from arena.core.vector import Vector2D


@dataclass
class ActionExecutor:
    """Translate an agent's decision into movement velocity."""

    movement_speed: float = 50.0

    def __post_init__(self) -> None:
        """Validate the movement configuration."""
        if self.movement_speed <= 0:
            raise ValueError("Movement speed must be greater than zero.")

    def execute(self, agent: Agent, decision: AgentDecision) -> None:
        """Apply a decision by setting the agent's velocity."""
        if not agent.alive:
            return

        if decision.action == DecisionType.IDLE:
            agent.velocity = Vector2D(0.0, 0.0)
            return

        direction = decision.direction.normalized()
        agent.velocity = direction * self.movement_speed
