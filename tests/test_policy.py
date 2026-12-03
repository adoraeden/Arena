
from arena.agents.agent import Agent
from arena.agents.decision import (
    AgentDecision,
    DecisionSystem,
    DecisionType,
    RuleBasedPolicy,
)
from arena.agents.policy import AgentPolicy
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation


class IdlePolicy:
    """A simple policy that always tells an agent to stay still."""

    def decide(self, perception):
        return AgentDecision(
            action=DecisionType.IDLE,
            direction=Vector2D(0.0, 0.0),
        )


def test_rule_based_policy_satisfies_agent_policy() -> None:
    policy: AgentPolicy = RuleBasedPolicy()

    assert isinstance(policy, AgentPolicy)


def test_decision_system_remains_compatible() -> None:
    policy = DecisionSystem()

    assert isinstance(policy, RuleBasedPolicy)


def test_simulation_uses_rule_based_policy_by_default() -> None:
    simulation = Simulation()

    assert isinstance(simulation.decision_system, RuleBasedPolicy)


def test_simulation_accepts_a_different_policy() -> None:
    policy = IdlePolicy()
    simulation = Simulation(decision_system=policy)

    assert simulation.decision_system is policy
    assert isinstance(simulation.decision_system, AgentPolicy)


def test_simulation_uses_injected_policy_to_make_decisions() -> None:
    policy = IdlePolicy()
    simulation = Simulation(decision_system=policy)

    agent = Agent(
        position=Vector2D(50.0, 50.0),
        velocity=Vector2D(0.0, 0.0),
    )
    simulation.add_agent(agent)

    decision = simulation.decide_agent(agent)

    assert decision.action == DecisionType.IDLE
    assert decision.direction == Vector2D(0.0, 0.0)


def test_default_policy_prioritizes_boundary_avoidance_over_resource_seeking() -> None:
    simulation = Simulation()

    agent = Agent(
        position=Vector2D(10.0, 350.0),
        velocity=Vector2D(0.0, 0.0),
    )
    resource = Resource(
        position=Vector2D(500.0, 350.0),
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    decision = simulation.decide_agent(agent)

    assert decision.action == DecisionType.AVOID_BOUNDARY
    assert decision.direction == Vector2D(1.0, 0.0)