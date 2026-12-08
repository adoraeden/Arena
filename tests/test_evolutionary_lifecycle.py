import numpy as np
import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.evolution.reproduction import ReproductionManager
from arena.evolution.selection import SelectionManager
from arena.intelligence.genome import NeuralNetworkGenome
from arena.intelligence.mutation import GenomeMutator
from arena.simulation.engine import Simulation


def create_agent(
    resources: float,
    survival_time: float,
    energy: float = 100.0,
) -> Agent:
    return Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        resources_collected=resources,
        survival_time=survival_time,
        energy=energy,
    )


def test_complete_evolutionary_lifecycle() -> None:
    simulation = Simulation()

    strong_agent = create_agent(
        resources=20,
        survival_time=10,
        energy=100,
    )

    weak_agent = create_agent(
        resources=1,
        survival_time=1,
        energy=20,
    )

    simulation.add_agent(strong_agent)
    simulation.add_agent(weak_agent)

    # Step 1: Select the strongest agent.
    candidates = simulation.select_reproduction_candidates()

    assert candidates == [strong_agent]

    # Step 2: Reproduce the selected agent.
    offspring = simulation.reproduce_agent(candidates[0])

    assert offspring is not None
    assert offspring in simulation.agents

    # Step 3: Verify population and energy changes.
    assert len(simulation.agents) == 3
    assert strong_agent.energy == 70
    assert offspring.energy == 30

    # Step 4: Record the first generation.
    first_snapshot = simulation.record_generation_statistics()

    assert first_snapshot.generation_number == 1
    assert first_snapshot.total_agents == 3
    assert first_snapshot.living_agents == 3
    assert first_snapshot.dead_agents == 0
    assert first_snapshot.best_fitness == 30
    assert first_snapshot.average_fitness == pytest.approx(32 / 3)

    # Step 5: Advance and record the next generation.
    assert simulation.advance_generation() == 2

    second_snapshot = simulation.record_generation_statistics()

    assert second_snapshot.generation_number == 2
    assert len(simulation.generation_manager.history) == 2

    # Advancing generations must not reset the population.
    assert len(simulation.agents) == 3


def create_genome(value: float) -> NeuralNetworkGenome:
    return NeuralNetworkGenome(
        input_size=11,
        hidden_size=16,
        output_size=4,
        parameters=np.full(260, value),
    )

def test_fitness_selection_reproduces_neural_agent() -> None:
    reproduction_manager = ReproductionManager(
        genome_mutator=GenomeMutator(
            mutation_rate=0.0,
            seed=42,
        )
    )

    simulation = Simulation(
        selection_manager=SelectionManager(selection_ratio=0.5),
        reproduction_manager=reproduction_manager,
    )

    strong_agent = create_agent(
        resources=20,
        survival_time=10,
    )
    strong_agent.genome = create_genome(1.0)

    weak_agent = create_agent(
        resources=1,
        survival_time=1,
    )
    weak_agent.genome = create_genome(2.0)

    simulation.add_agent(strong_agent)
    simulation.add_agent(weak_agent)

    selected = simulation.select_reproduction_candidates()

    assert selected == [strong_agent]

    offspring = simulation.reproduce_selected_candidates()

    assert len(offspring) == 1

    child = offspring[0]

    assert child.genome is not None
    assert np.array_equal(
        child.genome.parameters,
        strong_agent.genome.parameters,
    )

    assert child.genome is not strong_agent.genome
    assert not np.shares_memory(
        child.genome.parameters,
        strong_agent.genome.parameters,
    )

    assert strong_agent.energy == 70.0
    assert weak_agent.energy == 100.0
    assert len(simulation.agents) == 3