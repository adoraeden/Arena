from dataclasses import dataclass
from math import ceil

from arena.agents.agent import Agent
from arena.evolution.fitness import FitnessEvaluator


@dataclass
class SelectionManager:
    """Select high-performing living agents using fitness rankings."""

    selection_ratio: float = 0.5

    def __post_init__(self) -> None:
        """Validate the selection ratio."""
        if not 0 < self.selection_ratio <= 1:
            raise ValueError(
                "Selection ratio must be greater than zero and at most one."
            )

    def select(
        self,
        agents: list[Agent],
        evaluator: FitnessEvaluator,
    ) -> list[Agent]:
        """Return the highest-fitness living agents."""
        living_agents = [agent for agent in agents if agent.alive]

        if not living_agents:
            return []

        ranked_agents = sorted(
            living_agents,
            key=evaluator.evaluate,
            reverse=True,
        )

        selection_count = ceil(len(ranked_agents) * self.selection_ratio)

        return ranked_agents[:selection_count]
