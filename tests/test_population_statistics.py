from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from arena.agents.agent import Agent
from arena.analytics.population import PopulationStatistics
from arena.core.vector import Vector2D
from arena.evolution.fitness import FitnessEvaluator
from arena.intelligence.genome import NeuralNetworkGenome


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

def create_genome(
    value: float,
    hidden_size: int = 16,
) -> NeuralNetworkGenome:
    parameter_count = (
        hidden_size * 11
        + hidden_size
        + 4 * hidden_size
        + 4
    )

    return NeuralNetworkGenome(
        input_size=11,
        hidden_size=hidden_size,
        output_size=4,
        parameters=np.full(parameter_count, value),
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



def test_population_calculates_average_genome_diversity() -> None:
    first = create_agent()
    second = create_agent()
    third = create_agent()

    first.genome = create_genome(0.0)
    second.genome = create_genome(1.0)
    third.genome = create_genome(3.0)

    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=[first, second, third],
        evaluator=FitnessEvaluator(),
    )

    assert statistics.genome_diversity == pytest.approx(2.0)


def test_identical_genomes_have_zero_diversity() -> None:
    first = create_agent()
    second = create_agent()

    first.genome = create_genome(2.0)
    second.genome = create_genome(2.0)

    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=[first, second],
        evaluator=FitnessEvaluator(),
    )

    assert statistics.genome_diversity == 0.0


def test_single_neural_agent_has_zero_genome_diversity() -> None:
    agent = create_agent()
    agent.genome = create_genome(1.0)

    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=[agent],
        evaluator=FitnessEvaluator(),
    )

    assert statistics.genome_diversity == 0.0


def test_agents_without_genomes_do_not_contribute_to_diversity() -> None:
    first = create_agent()
    second = create_agent()

    first.genome = create_genome(1.0)

    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=[first, second],
        evaluator=FitnessEvaluator(),
    )

    assert statistics.genome_diversity == 0.0


def test_dead_agents_do_not_contribute_to_genome_diversity() -> None:
    living = create_agent()
    dead = create_agent(energy=0.0)

    living.genome = create_genome(1.0)
    dead.genome = create_genome(10.0)

    statistics = PopulationStatistics.calculate(
        generation_number=1,
        agents=[living, dead],
        evaluator=FitnessEvaluator(),
    )

    assert statistics.genome_diversity == 0.0


def test_population_rejects_different_genome_architectures() -> None:
    first = create_agent()
    second = create_agent()

    first.genome = create_genome(1.0, hidden_size=16)
    second.genome = create_genome(2.0, hidden_size=15)

    with pytest.raises(ValueError, match="same architecture"):
        PopulationStatistics.calculate(
            generation_number=1,
            agents=[first, second],
            evaluator=FitnessEvaluator(),
        )
