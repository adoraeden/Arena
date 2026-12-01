from collections.abc import Sequence

from arena.agents.agent import Agent
from arena.analytics.population import PopulationStatistics
from arena.evolution.fitness import FitnessEvaluator


class GenerationManager:
    def __init__(
        self,
        evaluator: FitnessEvaluator | None = None,
    ) -> None:
        self.generation_number = 1
        self.evaluator = evaluator or FitnessEvaluator()
        self.history: list[PopulationStatistics] = []

    def record_statistics(
        self,
        agents: Sequence[Agent],
    ) -> PopulationStatistics:
        snapshot = PopulationStatistics.calculate(
            generation_number=self.generation_number,
            agents=agents,
            evaluator=self.evaluator,
        )

        self.history.append(snapshot)
        return snapshot

    def advance_generation(self) -> int:
        self.generation_number += 1
        return self.generation_number
