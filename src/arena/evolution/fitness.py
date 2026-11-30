from dataclasses import dataclass

from arena.agents.agent import Agent


@dataclass
class FitnessEvaluator:
    """Calculate agent fitness from measurable survival performance."""

    resource_weight: float = 1.0
    survival_weight: float = 1.0

    def __post_init__(self) -> None:
        """Validate fitness weights."""
        if self.resource_weight < 0:
            raise ValueError("Resource weight cannot be negative.")

        if self.survival_weight < 0:
            raise ValueError("Survival weight cannot be negative.")

        if self.resource_weight == 0 and self.survival_weight == 0:
            raise ValueError("At least one fitness weight must be positive.")

    def evaluate(self, agent: Agent) -> float:
        """Calculate an agent's fitness score."""
        resource_score = agent.resources_collected * self.resource_weight
        survival_score = agent.survival_time * self.survival_weight

        return resource_score + survival_score
