from dataclasses import FrozenInstanceError

import pytest

from arena.agents.agent import Agent
from arena.analytics.population import PopulationStatistics
from arena.core.vector import Vector2D
from arena.evolution.fitness import FitnessEvaluator


def create_agent(
    resources: float = 0.0,
    survival_time: float = 0.0,
    energy: float = 100.0,
) -> Agent:
    return Agent(
        position=Vector2D(10, 10),
        velocity=Vector2D(0, 0),
        resources_collected=resources,
        survival_time=survival_time,
        energy=energy,
    )


def test_population_counts_living_and_dead_agents() -> None:
    agents = [
        create_agent(resources=20, survival_time=10),
        create_agent(resources=5, survival_time=15),
        create_agent(resources=100, survival_time=100, energy=0),
    ]

    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=agents,
        evaluator=FitnessEvaluator(),
    )

    assert statistics.total_agents == 3
    assert statistics.living_agents == 2
    assert statistics.dead_agents == 1


def test_population_calculates_average_fitness() -> None:
    agents = [
        create_agent(resources=20, survival_time=10),
        create_agent(resources=5, survival_time=15),
    ]

    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=agents,
        evaluator=FitnessEvaluator(),
    )

    assert statistics.average_fitness == pytest.approx(25.0)


def test_population_finds_best_fitness() -> None:
    agents = [
        create_agent(resources=20, survival_time=10),
        create_agent(resources=5, survival_time=15),
    ]

    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=agents,
        evaluator=FitnessEvaluator(),
    )

    assert statistics.best_fitness == 30.0


def test_dead_agents_are_excluded_from_fitness_statistics() -> None:
    agents = [
        create_agent(resources=20, survival_time=10),
        create_agent(resources=100, survival_time=100, energy=0),
    ]

    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=agents,
        evaluator=FitnessEvaluator(),
    )

    assert statistics.average_fitness == 30.0
    assert statistics.best_fitness == 30.0


def test_empty_population_returns_zero_statistics() -> None:
    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=[],
        evaluator=FitnessEvaluator(),
    )

    assert statistics.total_agents == 0
    assert statistics.living_agents == 0
    assert statistics.dead_agents == 0
    assert statistics.average_fitness == 0.0
    assert statistics.best_fitness == 0.0


def test_all_dead_population_returns_zero_fitness() -> None:
    agents = [
        create_agent(resources=50, survival_time=30, energy=0),
        create_agent(resources=20, survival_time=10, energy=0),
    ]

    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=agents,
        evaluator=FitnessEvaluator(),
    )

    assert statistics.total_agents == 2
    assert statistics.living_agents == 0
    assert statistics.dead_agents == 2
    assert statistics.average_fitness == 0.0
    assert statistics.best_fitness == 0.0


def test_population_statistics_are_immutable() -> None:
    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=[create_agent(resources=10)],
        evaluator=FitnessEvaluator(),
    )

    with pytest.raises(FrozenInstanceError):
        statistics.generation_number = 2


def test_snapshot_does_not_change_when_agent_changes() -> None:
    agent = create_agent(resources=10, survival_time=5)

    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=[agent],
        evaluator=FitnessEvaluator(),
    )

    agent.resources_collected = 100
    agent.survival_time = 100

    assert statistics.average_fitness == 15.0
    assert statistics.best_fitness == 15.0
