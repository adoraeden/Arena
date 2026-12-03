from arena.agents.decision import DecisionSystem, RuleBasedPolicy
from arena.agents.policy import AgentPolicy
from arena.simulation.engine import Simulation


def test_rule_based_policy_satisfies_agent_policy() -> None:
    policy: AgentPolicy = RuleBasedPolicy()

    assert isinstance(policy, AgentPolicy)


def test_decision_system_remains_compatible() -> None:
    policy = DecisionSystem()

    assert isinstance(policy, RuleBasedPolicy)


def test_simulation_uses_rule_based_policy_by_default() -> None:
    simulation = Simulation()

    assert isinstance(simulation.decision_system, RuleBasedPolicy)
