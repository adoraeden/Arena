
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
        dead_agent_color: tuple[int, int, int] = (120, 120, 120),
    ):
        self.window = window
        self.agent_color = agent_color
        self.resource_color = resource_color
        self.low_resource_color = (240, 200, 70)
        self.world_color = world_color
        self.dead_agent_color = dead_agent_color

        # Energy bar settings
        self.energy_bar_width = 24
        self.energy_bar_height = 4
        self.energy_bar_background_color = (50, 50, 50)
        self.energy_bar_color = (80, 200, 120)
        self.warning_energy_color = (240, 200, 70)
        self.critical_energy_color = (220, 60, 60)

        # Resource text settings
        self.resource_text_color = (220, 220, 220)
        self.resource_font_size = 14

        if not pygame.font.get_init():
            pygame.font.init()

        self.resource_font = pygame.font.Font(
            None,
            self.resource_font_size,
        )

    def render(self, simulation: Simulation) -> None:
        """Render the world, resources, and agents."""

        pygame.draw.rect(
            self.window.screen,
            self.world_color,
            (0, 0, simulation.world.width, simulation.world.height),
            width=2,
        )

        # Draw resources
        for resource in simulation.resources:
            if resource.quantity <= 0:
                continue

            position = (
                round(resource.position.x),
                round(resource.position.y),
            )

            color = (
                self.resource_color
                if resource.quantity > 50
                else self.low_resource_color
            )

            pygame.draw.circle(
                self.window.screen,
                color,
                position,
                resource.radius,
            )

        # Draw living agents and archived dead agents
        agents_to_render = [
            *simulation.agents,
            *simulation.dead_agents,
        ]

        for agent in agents_to_render:
            position = (
                round(agent.position.x),
                round(agent.position.y),
            )

            color = self.agent_color if agent.alive else self.dead_agent_color

            pygame.draw.circle(
                self.window.screen,
                color,
                position,
                agent.radius,
            )

            self._draw_energy_bar(agent, position)
            self._draw_resource_text(agent, position)

    def _draw_energy_bar(
        self,
        agent,
        position: tuple[int, int],
    ) -> None:
        """Draw an energy bar above an agent."""

        x = position[0] - self.energy_bar_width // 2
        y = position[1] - agent.radius - self.energy_bar_height - 3

        background_rectangle = (
            x,
            y,
            self.energy_bar_width,
            self.energy_bar_height,
        )

        pygame.draw.rect(
            self.window.screen,
            self.energy_bar_background_color,
            background_rectangle,
        )

        energy_ratio = agent.energy / agent.max_energy if agent.alive else 0.0

        filled_width = round(self.energy_bar_width * energy_ratio)

        if energy_ratio <= 0.25:
            energy_color = self.critical_energy_color
        elif energy_ratio <= 0.50:
            energy_color = self.warning_energy_color
        else:
            energy_color = self.energy_bar_color

        if filled_width > 0:
            filled_rectangle = (
                x,
                y,
                filled_width,
                self.energy_bar_height,
            )

            pygame.draw.rect(
                self.window.screen,
                energy_color,
                filled_rectangle,
            )

    def _draw_resource_text(
        self,
        agent,
        position: tuple[int, int],
    ) -> None:
        """Display the agent's cumulative collected resources."""

        text = f"R: {agent.resources_collected:.1f}"

        text_surface = self.resource_font.render(
            text,
            True,
            self.resource_text_color,
        )

        text_rectangle = text_surface.get_rect(
            center=(
                position[0],
                position[1] + agent.radius + 11,
            )
        )

        self.window.screen.blit(
            text_surface,
            text_rectangle,
        )
