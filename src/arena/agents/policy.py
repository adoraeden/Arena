
from typing import Protocol, runtime_checkable

from arena.agents.decision import AgentDecision
from arena.agents.perception import AgentPerception


@runtime_checkable
class AgentPolicy(Protocol):
    """Define the interface for agent decision-making policies."""

    def decide(self, perception: AgentPerception) -> AgentDecision:
        """Choose a decision based on an agent's perception."""
        ...
