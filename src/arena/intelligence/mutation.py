
from dataclasses import dataclass, field

import numpy as np

from arena.intelligence.genome import NeuralNetworkGenome


@dataclass
class GenomeMutator:
    """Apply Gaussian mutations to neural network genomes."""

    mutation_rate: float = 0.1
    mutation_strength: float = 0.1
    seed: int | None = None
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate mutation settings and initialize the random generator."""
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("Mutation rate must be between zero and one.")

        if self.mutation_strength < 0:
            raise ValueError("Mutation strength cannot be negative.")

        self.rng = np.random.default_rng(self.seed)

    def mutate(self, genome: NeuralNetworkGenome) -> NeuralNetworkGenome:
        """Return a new genome with selected parameters mutated."""
        parameters = genome.parameters.copy()

        mutation_mask = self.rng.random(parameters.size) < self.mutation_rate

        changes = self.rng.normal(
            loc=0.0,
            scale=self.mutation_strength,
            size=parameters.size,
        )

        parameters[mutation_mask] += changes[mutation_mask]

        return NeuralNetworkGenome(
            input_size=genome.input_size,
            hidden_size=genome.hidden_size,
            output_size=genome.output_size,
            parameters=parameters,
        )
