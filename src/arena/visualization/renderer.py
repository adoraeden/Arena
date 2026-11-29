
import pygame

from arena.simulation.engine import Simulation
from arena.visualization.window import SimulationWindow


class SimulationRenderer:
    """Draw simulation entities onto the application window."""

    def __init__(
        self,
        window: SimulationWindow,
        agent_radius: int = 8,
        agent_color: tuple[int, int, int] = (70, 180, 255),
    ) -> None:
        if agent_radius <= 0:
            raise ValueError("Agent radius must be greater than zero.")

        self.window = window
        self.agent_radius = agent_radius
        self.agent_color = agent_color

    def render(self, simulation: Simulation) -> None:
        """Draw every agent at its current position."""
        for agent in simulation.agents:
            position = (
                round(agent.position.x),
                round(agent.position.y),
            )

            pygame.draw.circle(
                self.window.screen,
                self.agent_color,
                position,
                self.agent_radius,
            )
