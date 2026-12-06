import random
from dataclasses import dataclass, field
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


@dataclass
class TournamentSelectionManager:
    """Select agents through repeated fitness tournaments."""

    selection_ratio: float = 0.5
    tournament_size: int = 3
    rng: random.Random = field(default_factory=random.Random)

    def __post_init__(self) -> None:
        """Validate tournament selection configuration."""
        if not 0 < self.selection_ratio <= 1:
            raise ValueError(
                "Selection ratio must be greater than zero and at most one."
            )

        if self.tournament_size < 1:
            raise ValueError("Tournament size must be at least one.")

    def select(
        self,
        agents: list[Agent],
        evaluator: FitnessEvaluator,
    ) -> list[Agent]:
        """Select unique living agents through fitness tournaments."""
        remaining_agents = [agent for agent in agents if agent.alive]

        if not remaining_agents:
            return []

        selection_count = ceil(len(remaining_agents) * self.selection_ratio)

        selected_agents = []

        for _ in range(selection_count):
            contestants = self.rng.sample(
                remaining_agents,
                k=min(self.tournament_size, len(remaining_agents)),
            )

            winner = max(contestants, key=evaluator.evaluate)
            selected_agents.append(winner)

            remaining_agents = [
                agent for agent in remaining_agents if agent is not winner
            ]

        return selected_agents
