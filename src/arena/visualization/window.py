
import pygame


class SimulationWindow:
    """Manage the graphical window for ARENA."""

    def __init__(
        self,
        width: int = 1000,
        height: int = 700,
        title: str = "ARENA — Adaptive Intelligence Research Platform",
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Window dimensions must be positive.")

        pygame.init()

        self.width = width
        self.height = height

        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption(title)

        self.clock = pygame.time.Clock()
        self.running = True

    def handle_events(self) -> None:
        """Process events received by the window."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

    def clear(self) -> None:
        """Clear the screen before drawing another frame."""
        self.screen.fill((20, 24, 32))

    def display(self) -> None:
        """Present the completed frame."""
        pygame.display.flip()

    def close(self) -> None:
        """Shut down Pygame."""
        pygame.quit()
