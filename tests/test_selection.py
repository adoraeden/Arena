import random

import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.evolution.fitness import FitnessEvaluator
from arena.evolution.selection import (
    SelectionManager,
    TournamentSelectionManager,
)
from arena.simulation.engine import Simulation


def create_agent(
    resources: float = 0.0,
    survival_time: float = 0.0,
    alive: bool = True,
) -> Agent:
    return Agent(
        position=Vector2D(50, 50),
        velocity=Vector2D(0, 0),
        resources_collected=resources,
        survival_time=survival_time,
        alive=alive,
    )


def test_selection_manager_uses_default_ratio() -> None:
    manager = SelectionManager()

    assert manager.selection_ratio == 0.5


def test_selection_rejects_zero_ratio() -> None:
    with pytest.raises(ValueError):
        SelectionManager(selection_ratio=0.0)


def test_selection_rejects_negative_ratio() -> None:
    with pytest.raises(ValueError):
        SelectionManager(selection_ratio=-0.5)


def test_selection_rejects_ratio_above_one() -> None:
    with pytest.raises(ValueError):
        SelectionManager(selection_ratio=1.5)


def test_selection_returns_highest_fitness_agents() -> None:
    manager = SelectionManager(selection_ratio=0.4)
    evaluator = FitnessEvaluator()

    agents = [
        create_agent(resources=45),
        create_agent(resources=90),
        create_agent(resources=30),
        create_agent(resources=75),
        create_agent(resources=60),
    ]

    selected = manager.select(agents, evaluator)

    assert selected == [agents[1], agents[3]]


def test_selection_excludes_dead_agents() -> None:
    manager = SelectionManager(selection_ratio=1.0)
    evaluator = FitnessEvaluator()

    living_agent = create_agent(resources=20)
    dead_agent = create_agent(resources=100, alive=False)

    selected = manager.select(
        [living_agent, dead_agent],
        evaluator,
    )

    assert selected == [living_agent]


def test_selection_returns_empty_list_for_empty_population() -> None:
    manager = SelectionManager()
    evaluator = FitnessEvaluator()

    assert manager.select([], evaluator) == []


def test_selection_returns_empty_list_when_all_agents_are_dead() -> None:
    manager = SelectionManager()
    evaluator = FitnessEvaluator()

    agents = [
        create_agent(resources=20, alive=False),
        create_agent(resources=50, alive=False),
    ]

    assert manager.select(agents, evaluator) == []


def test_selection_selects_at_least_one_living_agent() -> None:
    manager = SelectionManager(selection_ratio=0.1)
    evaluator = FitnessEvaluator()

    agents = [
        create_agent(resources=10),
        create_agent(resources=20),
        create_agent(resources=30),
    ]

    selected = manager.select(agents, evaluator)

    assert len(selected) == 1
    assert selected[0] is agents[2]


def test_selection_ratio_one_selects_every_living_agent() -> None:
    manager = SelectionManager(selection_ratio=1.0)
    evaluator = FitnessEvaluator()

    agents = [
        create_agent(resources=10),
        create_agent(resources=20),
        create_agent(resources=30),
    ]

    selected = manager.select(agents, evaluator)

    assert len(selected) == len(agents)
    assert all(any(item is agent for item in selected) for agent in agents)


def test_selection_uses_survival_time_in_fitness() -> None:
    manager = SelectionManager(selection_ratio=0.5)
    evaluator = FitnessEvaluator()

    first = create_agent(resources=10, survival_time=10)
    second = create_agent(resources=5, survival_time=40)

    selected = manager.select([first, second], evaluator)

    assert selected == [second]


def test_selection_preserves_population_order_for_equal_fitness() -> None:
    manager = SelectionManager(selection_ratio=0.5)
    evaluator = FitnessEvaluator()

    first = create_agent(resources=50)
    second = create_agent(resources=50)

    selected = manager.select([first, second], evaluator)

    assert selected == [first]


def test_selection_does_not_modify_original_population() -> None:
    manager = SelectionManager(selection_ratio=0.5)
    evaluator = FitnessEvaluator()

    agents = [
        create_agent(resources=10),
        create_agent(resources=20),
        create_agent(resources=30),
    ]
    original_population = agents.copy()

    manager.select(agents, evaluator)

    assert agents == original_population


def test_simulation_selects_reproduction_candidates() -> None:
    simulation = Simulation()
    first = create_agent(resources=10)
    second = create_agent(resources=50)
    third = create_agent(resources=30)

    simulation.selection_manager.selection_ratio = 0.5

    simulation.add_agent(first)
    simulation.add_agent(second)
    simulation.add_agent(third)

    selected = simulation.select_reproduction_candidates()

    assert selected == [second, third]


def test_simulation_uses_custom_selection_ratio() -> None:
    simulation = Simulation(selection_manager=SelectionManager(selection_ratio=1.0))

    first = create_agent(resources=10)
    second = create_agent(resources=20)

    simulation.add_agent(first)
    simulation.add_agent(second)

    selected = simulation.select_reproduction_candidates()

    assert len(selected) == 2
    assert first in selected
    assert second in selected


def test_tournament_selection_uses_default_configuration() -> None:
    manager = TournamentSelectionManager()

    assert manager.selection_ratio == 0.5
    assert manager.tournament_size == 3


def test_tournament_selection_rejects_zero_ratio() -> None:
    with pytest.raises(ValueError):
        TournamentSelectionManager(selection_ratio=0.0)


def test_tournament_selection_rejects_invalid_tournament_size() -> None:
    with pytest.raises(ValueError):
        TournamentSelectionManager(tournament_size=0)


def test_tournament_selection_returns_unique_living_agents() -> None:
    manager = TournamentSelectionManager(
        selection_ratio=1.0,
        tournament_size=2,
        rng=random.Random(42),
    )
    evaluator = FitnessEvaluator()

    agents = [
        create_agent(resources=10),
        create_agent(resources=20),
        create_agent(resources=30),
        create_agent(resources=40),
    ]

    selected = manager.select(agents, evaluator)

    assert len(selected) == 4
    assert len({id(agent) for agent in selected}) == 4


def test_tournament_selection_excludes_dead_agents() -> None:
    manager = TournamentSelectionManager(selection_ratio=1.0)
    evaluator = FitnessEvaluator()

    living = create_agent(resources=20)
    dead = create_agent(resources=100, alive=False)

    selected = manager.select([living, dead], evaluator)

    assert selected == [living]


def test_tournament_selection_returns_empty_for_empty_population() -> None:
    manager = TournamentSelectionManager()

    assert manager.select([], FitnessEvaluator()) == []


def test_tournament_selection_is_reproducible_with_same_seed() -> None:
    import random

    evaluator = FitnessEvaluator()
    agents = [
        create_agent(resources=10),
        create_agent(resources=20),
        create_agent(resources=30),
        create_agent(resources=40),
        create_agent(resources=50),
    ]

    first_manager = TournamentSelectionManager(
        selection_ratio=0.6,
        tournament_size=2,
        rng=random.Random(42),
    )
    second_manager = TournamentSelectionManager(
        selection_ratio=0.6,
        tournament_size=2,
        rng=random.Random(42),
    )

    first = first_manager.select(agents, evaluator)
    second = second_manager.select(agents, evaluator)

    assert first == second
