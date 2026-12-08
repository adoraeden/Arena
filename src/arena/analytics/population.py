
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from arena.agents.agent import Agent
from arena.evolution.fitness import FitnessEvaluator


@dataclass(frozen=True)
class PopulationStatistics:
    generation_number: int
    total_agents: int
    living_agents: int
    dead_agents: int
    average_fitness: float
    best_fitness: float
    generation_average_fitness: float
    generation_best_fitness: float
    genome_diversity: float

    @classmethod
    def calculate(
        cls,
        generation_number: int,
        agents: Sequence[Agent],
        evaluator: FitnessEvaluator,
    ) -> "PopulationStatistics":
        living_agents = [agent for agent in agents if agent.alive]

        dead_agents = len(agents) - len(living_agents)

        fitness_scores = [
            evaluator.evaluate(agent) for agent in living_agents
        ]

        generation_fitness_scores = [
            evaluator.evaluate(agent) for agent in agents
        ]

        average_fitness = (
            sum(fitness_scores) / len(fitness_scores)
            if fitness_scores
            else 0.0
        )

        best_fitness = max(fitness_scores, default=0.0)

        generation_average_fitness = (
            sum(generation_fitness_scores) / len(generation_fitness_scores)
            if generation_fitness_scores
            else 0.0
        )

        generation_best_fitness = max(
            generation_fitness_scores,
            default=0.0,
        )

        neural_agents = [
            agent
            for agent in living_agents
            if agent.genome is not None
        ]

        architectures = {
            (
                agent.genome.input_size,
                agent.genome.hidden_size,
                agent.genome.output_size,
            )
            for agent in neural_agents
            if agent.genome is not None
        }

        if len(architectures) > 1:
            raise ValueError(
                "Neural genomes must share the same architecture "
                "to measure population diversity."
            )

        genomes = [
            agent.genome.parameters
            for agent in neural_agents
            if agent.genome is not None
        ]

        if len(genomes) < 2:
            genome_diversity = 0.0
        else:
            pairwise_distances = [
                np.linalg.norm(first - second) / np.sqrt(first.size)
                for first, second in combinations(genomes, 2)
            ]

            genome_diversity = float(
                sum(pairwise_distances) / len(pairwise_distances)
            )

        return cls(
            generation_number=generation_number,
            total_agents=len(agents),
            living_agents=len(living_agents),
            dead_agents=dead_agents,
            average_fitness=average_fitness,
            best_fitness=best_fitness,
            generation_average_fitness=generation_average_fitness,
            generation_best_fitness=generation_best_fitness,
            genome_diversity=genome_diversity,
        )
