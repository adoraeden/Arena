
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from arena.core.vector import Vector2D
from arena.intelligence.genome import NeuralNetworkGenome

if TYPE_CHECKING:
    from arena.intelligence.policy import NeuralNetworkPolicy


@dataclass
class Agent:
    """Represent an entity that can move, collect resources and survive."""

    position: Vector2D
    velocity: Vector2D
    radius: int = 8
    resources_collected: float = 0.0
    energy: float = 100.0
    max_energy: float = 100.0
    alive: bool = True
    survival_time: float = 0.0
    age: float = 0.0
    max_lifespan: float = 1000.0
    genome: NeuralNetworkGenome | None = None
    neural_policy: NeuralNetworkPolicy | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _policy_genome: NeuralNetworkGenome | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate the agent's physical and energy properties."""
        if self.radius <= 0:
            raise ValueError("Agent radius must be greater than zero.")

        if self.resources_collected < 0:
            raise ValueError("Collected resources cannot be negative.")

        if self.max_energy <= 0:
            raise ValueError("Maximum energy must be greater than zero.")

        if self.energy < 0:
            raise ValueError("Energy cannot be negative.")

        if self.energy > self.max_energy:
            raise ValueError("Energy cannot exceed maximum energy.")

        if self.survival_time < 0:
            raise ValueError("Survival time cannot be negative.")

        if self.energy == 0:
            self.die()

        if self.age < 0:
            raise ValueError("Agent age cannot be negative.")

        if self.max_lifespan <= 0:
            raise ValueError("Maximum lifespan must be greater than zero.")

        if self.age >= self.max_lifespan:
            self.die()

    def get_neural_policy(self) -> NeuralNetworkPolicy | None:
        """Return the cached neural policy for this agent's genome."""
        if self.genome is None:
            self.neural_policy = None
            self._policy_genome = None
            return None

        if self._policy_genome is not self.genome:
            from arena.intelligence.policy import NeuralNetworkPolicy

            self.neural_policy = NeuralNetworkPolicy(self.genome.to_network())
            self._policy_genome = self.genome

        return self.neural_policy 

    def die(self) -> None:
        """Mark the agent as dead."""
        self.alive = False

    def update(self, delta_time: float) -> None:
        """Update the position and survival time of a living agent."""
        if delta_time < 0:
            raise ValueError("Delta time cannot be negative.")

        if not self.alive:
            return

        remaining_lifespan = self.max_lifespan - self.age
        active_time = min(delta_time, remaining_lifespan)

        displacement = self.velocity * active_time
        self.position = self.position + displacement

        self.age += active_time
        self.survival_time += active_time

        if self.age >= self.max_lifespan:
            self.die()

    def receive_resources(self, amount: float) -> None:
        """Add collected resources to a living agent."""
        if amount < 0:
            raise ValueError("Collected amount cannot be negative.")

        if not self.alive:
            return

        self.resources_collected += amount

    def consume_energy(self, amount: float) -> float:
        """Consume available energy and return the amount consumed."""
        if amount < 0:
            raise ValueError("Energy consumption cannot be negative.")

        if not self.alive:
            return 0.0

        consumed = min(amount, self.energy)
        self.energy -= consumed

        if self.energy == 0:
            self.die()

        return consumed

    def restore_energy(self, amount: float) -> float:
        """Restore energy without exceeding the maximum or reviving an agent."""
        if amount < 0:
            raise ValueError("Energy restoration cannot be negative.")

        if not self.alive:
            return 0.0

        restored = min(amount, self.max_energy - self.energy)
        self.energy += restored

        return restored
