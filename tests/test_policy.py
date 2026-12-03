from arena.agents.decision import DecisionSystem, RuleBasedPolicy
from arena.agents.policy import AgentPolicy


def test_rule_based_policy_satisfies_agent_policy() -> None:
    policy: AgentPolicy = RuleBasedPolicy()

    assert isinstance(policy, AgentPolicy)


def test_decision_system_remains_compatible() -> None:
    policy = DecisionSystem()

    assert isinstance(policy, RuleBasedPolicy)
