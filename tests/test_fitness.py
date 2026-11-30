import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.evolution.fitness import FitnessEvaluator


def create_agent(
    resources: float = 0.0,
    survival_time: float = 0.0,
) -> Agent:
    return Agent(
        position=Vector2D(10, 10),
        velocity=Vector2D(0, 0),
        resources_collected=resources,
        survival_time=survival_time,
    )


def test_fitness_evaluator_uses_default_weights() -> None:
    evaluator = FitnessEvaluator()

    assert evaluator.resource_weight == 1.0
    assert evaluator.survival_weight == 1.0


def test_fitness_calculates_resources_and_survival() -> None:
    evaluator = FitnessEvaluator()
    agent = create_agent(resources=30, survival_time=20)

    assert evaluator.evaluate(agent) == 50


def test_fitness_rewards_resource_collection() -> None:
    evaluator = FitnessEvaluator()
    agent = create_agent(resources=40, survival_time=10)

    assert evaluator.evaluate(agent) == 50


def test_fitness_rewards_survival_time() -> None:
    evaluator = FitnessEvaluator()
    agent = create_agent(resources=10, survival_time=60)

    assert evaluator.evaluate(agent) == 70


def test_fitness_supports_custom_weights() -> None:
    evaluator = FitnessEvaluator(
        resource_weight=2.0,
        survival_weight=0.5,
    )
    agent = create_agent(resources=20, survival_time=40)

    assert evaluator.evaluate(agent) == 60


def test_fitness_can_disable_resource_scoring() -> None:
    evaluator = FitnessEvaluator(
        resource_weight=0.0,
        survival_weight=1.0,
    )
    agent = create_agent(resources=100, survival_time=30)

    assert evaluator.evaluate(agent) == 30


def test_fitness_can_disable_survival_scoring() -> None:
    evaluator = FitnessEvaluator(
        resource_weight=1.0,
        survival_weight=0.0,
    )
    agent = create_agent(resources=30, survival_time=100)

    assert evaluator.evaluate(agent) == 30


def test_fitness_rejects_negative_resource_weight() -> None:
    with pytest.raises(ValueError):
        FitnessEvaluator(resource_weight=-1.0)


def test_fitness_rejects_negative_survival_weight() -> None:
    with pytest.raises(ValueError):
        FitnessEvaluator(survival_weight=-1.0)


def test_fitness_rejects_both_weights_being_zero() -> None:
    with pytest.raises(ValueError):
        FitnessEvaluator(
            resource_weight=0.0,
            survival_weight=0.0,
        )


def test_fitness_can_evaluate_dead_agents() -> None:
    evaluator = FitnessEvaluator()
    agent = create_agent(resources=20, survival_time=15)
    agent.consume_energy(100)

    assert not agent.alive
    assert evaluator.evaluate(agent) == 35
