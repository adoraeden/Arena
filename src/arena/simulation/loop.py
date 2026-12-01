from dataclasses import dataclass

from arena.simulation.engine import Simulation


@dataclass
class SimulationLoop:
    """Advance a simulation using consistent fixed time steps."""

    simulation: Simulation
    fixed_delta_time: float = 1.0 / 60.0
    accumulator: float = 0.0
    autonomous: bool = False

    def __post_init__(self) -> None:
        """Validate the loop configuration."""
        if self.fixed_delta_time <= 0:
            raise ValueError("Fixed delta time must be greater than zero.")

        if self.accumulator < 0:
            raise ValueError("Accumulator cannot be negative.")

    def advance(self, elapsed_time: float) -> int:
        """Accumulate elapsed time and perform available simulation steps."""
        if elapsed_time < 0:
            raise ValueError("Elapsed time cannot be negative.")

        self.accumulator += elapsed_time
        updates = 0

        while self.accumulator + 1e-12 >= self.fixed_delta_time:
            if self.autonomous:
                self.simulation.update_autonomous(self.fixed_delta_time)
            else:
                self.simulation.update(self.fixed_delta_time)

            self.accumulator -= self.fixed_delta_time

            if abs(self.accumulator) < 1e-12:
                self.accumulator = 0.0

            updates += 1

        return updates
