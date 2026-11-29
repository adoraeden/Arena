
from dataclasses import dataclass

from arena.simulation.runner import SimulationRunner
from arena.visualization.window import SimulationWindow


@dataclass
class Application:
    """Coordinate the simulation and its graphical window."""

    window: SimulationWindow
    runner: SimulationRunner
    target_fps: int = 60

    def __post_init__(self) -> None:
        """Validate application settings."""
        if self.target_fps <= 0:
            raise ValueError("Target FPS must be greater than zero.")

    def run(self) -> None:
        """Run the application until the window is closed."""
        self.runner.start()

        try:
            while self.window.running:
                self.window.handle_events()

                if not self.window.running:
                    break

                self.runner.tick()

                self.window.clear()
                self.window.display()

                self.window.clock.tick(self.target_fps)

        finally:
            self.window.close()
