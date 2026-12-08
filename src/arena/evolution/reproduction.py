from dataclasses import dataclass

from arena.agents.agent import Agent
from arena.intelligence.genome import NeuralNetworkGenome


@dataclass
class ReproductionManager:
    """Manage the creation of offspring from existing agents."""

    reproduction_energy_threshold: float = 60.0
    reproduction_energy_cost: float = 30.0

    def __post_init__(self) -> None:
        """Validate reproduction configuration."""
        if self.reproduction_energy_threshold <= 0:
            raise ValueError("Reproduction energy threshold must be greater than zero.")

        if self.reproduction_energy_cost <= 0:
            raise ValueError("Reproduction energy cost must be greater than zero.")

        if self.reproduction_energy_threshold < self.reproduction_energy_cost:
            raise ValueError(
                "Reproduction threshold cannot be less than reproduction cost."
            )

    def can_reproduce(self, agent: Agent) -> bool:
        """Check whether an agent meets the reproduction requirements."""
        return (
            agent.alive
            and agent.energy >= self.reproduction_energy_threshold
            and agent.energy > self.reproduction_energy_cost
        )

    def reproduce(self, parent: Agent) -> Agent | None:
        """Create an offspring by transferring energy from its parent."""
        if not self.can_reproduce(parent):
            return None

        offspring_genome = None

        if parent.genome is not None:
            offspring_genome = NeuralNetworkGenome(
                input_size=parent.genome.input_size,
                hidden_size=parent.genome.hidden_size,
                output_size=parent.genome.output_size,
                parameters=parent.genome.parameters,
            )

        offspring = Agent(
            position=parent.position,
            velocity=parent.velocity,
            radius=parent.radius,
            energy=self.reproduction_energy_cost,
            max_energy=parent.max_energy,
            genome=offspring_genome,
        )

        parent.consume_energy(self.reproduction_energy_cost)

        return offspring