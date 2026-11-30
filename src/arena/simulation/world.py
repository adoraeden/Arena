
from dataclasses import dataclass

from arena.agents.agent import Agent
from arena.core.vector import Vector2D


@dataclass(frozen=True)
class WorldBounds:
    """Define the rectangular boundaries of the simulation world."""

    width: int = 1000
    height: int = 700

    def __post_init__(self) -> None:
        """Validate world dimensions."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError("World dimensions must be positive.")

    def resolve(self, agent: Agent) -> None:
        """Keep an agent inside the world and reverse outward velocity."""
        radius = agent.radius

        if radius * 2 > self.width or radius * 2 > self.height:
            raise ValueError("Agent is too large to fit inside the world.")

        x = agent.position.x
        y = agent.position.y
        vx = agent.velocity.x
        vy = agent.velocity.y

        if x < radius:
            x = radius
            if vx < 0:
                vx = -vx

        elif x > self.width - radius:
            x = self.width - radius
            if vx > 0:
                vx = -vx

        if y < radius:
            y = radius
            if vy < 0:
                vy = -vy

        elif y > self.height - radius:
            y = self.height - radius
            if vy > 0:
                vy = -vy

        agent.position = Vector2D(x, y)
        agent.velocity = Vector2D(vx, vy)
