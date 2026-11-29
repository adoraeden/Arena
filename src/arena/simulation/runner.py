
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from arena.simulation.loop import SimulationLoop


@dataclass
class SimulationRunner:
    """Connect real-world elapsed time to the simulation loop."""

    simulation_loop: SimulationLoop
    speed_multiplier: float = 1.0
    clock: Callable[[], float] = field(
        default=time.perf_counter,
        repr=False,
    )
    _last_time: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the initial speed."""
        if self.speed_multiplier <= 0:
            raise ValueError("Speed multiplier must be greater than zero.")

    def start(self) -> None:
        """Start measuring real-world time."""
        self._last_time = self.clock()

    def set_speed(self, multiplier: float) -> None:
        """Change how quickly real time advances the simulation."""
        if multiplier <= 0:
            raise ValueError("Speed multiplier must be greater than zero.")

        if self._last_time is not None:
            self.tick()

        self.speed_multiplier = multiplier

    def tick(self) -> int:
        """Measure elapsed time and advance the simulation."""
        if self._last_time is None:
            self.start()
            return 0

        current_time = self.clock()
        elapsed_time = current_time - self._last_time

        if elapsed_time < 0:
            raise RuntimeError("The clock moved backwards.")

        self._last_time = current_time

        return self.simulation_loop.advance(
            elapsed_time * self.speed_multiplier
        )
