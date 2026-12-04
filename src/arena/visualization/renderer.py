import pygame

from arena.simulation.engine import Simulation
from arena.visualization.window import SimulationWindow


class SimulationRenderer:
    """Draw simulation entities onto the application window."""

    def __init__(
        self,
        window: SimulationWindow,
        agent_color: tuple[int, int, int] = (70, 180, 255),
        resource_color: tuple[int, int, int] = (100, 220, 120),
        world_color: tuple[int, int, int] = (90, 100, 120),
    ) -> None:
        self.window = window
        self.agent_color = agent_color
        self.resource_color = resource_color
        self.world_color = world_color

    def render(self, simulation: Simulation) -> None:
        """Draw the world boundary, resources and agents."""
        pygame.draw.rect(
            self.window.screen,
            self.world_color,
            (
                0,
                0,
                simulation.world.width,
                simulation.world.height,
            ),
            width=2,
        )

        for resource in simulation.resources:
            if resource.quantity <= 0:
                continue

            position = (
                round(resource.position.x),
                round(resource.position.y),
            )

            pygame.draw.circle(
                self.window.screen,
                self.resource_color,
                position,
                resource.radius,
            )

        for agent in simulation.agents:
            position = (
                round(agent.position.x),
                round(agent.position.y),
            )

            pygame.draw.circle(
                self.window.screen,
                self.agent_color,
                position,
                agent.radius,
            )
