
import numpy as np
import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.intelligence.genome import NeuralNetworkGenome
from arena.intelligence.policy import NeuralNetworkPolicy
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation


def create_agent(
    energy: float = 100.0,
    max_lifespan: float = 1000.0,
) -> Agent:
    return Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        energy=energy,
        max_lifespan=max_lifespan,
    )
def create_genome(value: float = 0.0) -> NeuralNetworkGenome:
    return NeuralNetworkGenome(
        input_size=11,
        hidden_size=16,
        output_size=4,
        parameters=np.full(260, value),
    )


def test_energy_exhaustion_during_update_archives_agent() -> None:
    simulation = Simulation(energy_consumption_rate=1.0)
    agent = create_agent(energy=1.0)

    simulation.add_agent(agent)
    simulation.update(2.0)

    assert agent.alive is False
    assert agent.energy == 0.0
    assert agent not in simulation.agents
    assert agent in simulation.dead_agents
    assert simulation.surviving_agent_count == 0
    assert simulation.dead_agent_count == 1
    assert agent.survival_time == pytest.approx(1.0)


def test_parent_death_does_not_remove_living_offspring() -> None:
    simulation = Simulation()

    parent = create_agent(
        energy=80.0,
        max_lifespan=1.0,
    )
    simulation.add_agent(parent)

    offspring = simulation.reproduce_agent(parent)

    assert offspring is not None
    assert parent.energy == pytest.approx(50.0)
    assert offspring.energy == pytest.approx(30.0)

    simulation.update(2.0)

    assert parent.alive is False
    assert parent in simulation.dead_agents
    assert parent not in simulation.agents

    assert offspring.alive is True
    assert offspring in simulation.agents
    assert offspring not in simulation.dead_agents

    assert simulation.surviving_agent_count == 1
    assert simulation.dead_agent_count == 1


def test_zero_time_update_does_not_change_agent_state() -> None:
    simulation = Simulation()
    agent = create_agent(energy=80.0)

    simulation.add_agent(agent)

    original_position = agent.position
    original_energy = agent.energy
    original_age = agent.age
    original_survival_time = agent.survival_time

    simulation.update(0.0)

    assert agent.position == original_position
    assert agent.energy == original_energy
    assert agent.age == original_age
    assert agent.survival_time == original_survival_time
    assert simulation.elapsed_time == 0.0
    assert simulation.surviving_agent_count == 1


def test_empty_simulation_can_advance_without_errors() -> None:
    simulation = Simulation()

    simulation.update(5.0)

    assert simulation.elapsed_time == pytest.approx(5.0)
    assert simulation.agents == []
    assert simulation.dead_agents == []
    assert simulation.surviving_agent_count == 0
    assert simulation.dead_agent_count == 0


def test_energy_death_during_harvesting_does_not_restore_energy() -> None:
    simulation = Simulation(
        energy_consumption_rate=1.0,
        collection_rate=10.0,
        energy_per_resource=2.0,
    )

    agent = create_agent(energy=1.0)
    resource = Resource(
        position=Vector2D(100, 100),
        quantity=100.0,
        regeneration_rate=0.0,
    )

    simulation.add_agent(agent)
    simulation.add_resource(resource)

    simulation.update(2.0)

    assert agent.alive is False
    assert agent.energy == 0.0
    assert agent.resources_collected == pytest.approx(10.0)
    assert resource.quantity == pytest.approx(90.0)
    assert agent in simulation.dead_agents
    assert agent not in simulation.agents



def test_agent_with_genome_uses_its_neural_policy(monkeypatch) -> None:
    simulation = Simulation()
    agent = create_agent()
    agent.genome = create_genome()

    simulation.add_agent(agent)

    expected_decision = object()

    def fake_decide(self, perception):
        return expected_decision

    monkeypatch.setattr(NeuralNetworkPolicy, "decide", fake_decide)

    result = simulation.decide_agent(agent)

    assert result is expected_decision


def test_agents_with_different_genomes_have_separate_policies() -> None:
    agent_a = create_agent()
    agent_b = create_agent()

    agent_a.genome = create_genome(0.0)
    agent_b.genome = create_genome(1.0)

    policy_a = agent_a.get_neural_policy()
    policy_b = agent_b.get_neural_policy()

    assert policy_a is not None
    assert policy_b is not None
    assert policy_a is not policy_b
    assert policy_a.network is not policy_b.network

    inputs = np.zeros(11)

    output_a = policy_a.network.forward(inputs)
    output_b = policy_b.network.forward(inputs)

    assert not np.array_equal(output_a, output_b)


def test_agent_without_genome_uses_rule_based_fallback() -> None:
    simulation = Simulation()
    agent = create_agent()

    simulation.add_agent(agent)

    expected_decision = object()

    class FakeDecisionSystem:
        def decide(self, perception):
            return expected_decision

    simulation.decision_system = FakeDecisionSystem()

    result = simulation.decide_agent(agent)

    assert result is expected_decision
    assert agent.neural_policy is None
