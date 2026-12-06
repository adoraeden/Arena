
from collections.abc import Sequence
from dataclasses import dataclass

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

        return cls(
            generation_number=generation_number,
            total_agents=len(agents),
            living_agents=len(living_agents),
            dead_agents=dead_agents,
            average_fitness=average_fitness,
            best_fitness=best_fitness,
            generation_average_fitness=generation_average_fitness,
            generation_best_fitness=generation_best_fitness,
        )
