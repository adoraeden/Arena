from arena.agents.decision import DecisionSystem
from arena.agents.policy import AgentPolicy


def test_decision_system_satisfies_agent_policy() -> None:
    policy: AgentPolicy = DecisionSystem()

    assert isinstance(policy, AgentPolicy)
