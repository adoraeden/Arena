
import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.experiments.selection_comparison import (
    _copy_population,
    compare_selection_strategies,
)


def create_agents() -> list[Agent]:
    """Create a starting population with different fitness values."""
    return [
        Agent(
            position=Vector2D(10, 10),
            velocity=Vector2D(0, 0),
            resources_collected=30,
            energy=100,
            survival_time=20,
        ),
        Agent(
            position=Vector2D(20, 20),
            velocity=Vector2D(0, 0),
            resources_collected=20,
            energy=100,
            survival_time=15,
        ),
        Agent(
            position=Vector2D(30, 30),
            velocity=Vector2D(0, 0),
            resources_collected=10,
            energy=100,
            survival_time=10,
        ),
        Agent(
            position=Vector2D(40, 40),
            velocity=Vector2D(0, 0),
            resources_collected=5,
            energy=100,
            survival_time=5,
        ),
    ]


def test_comparison_records_requested_generations():
    result = compare_selection_strategies(
        initial_agents=create_agents(),
        generations=4,
        seed=42,
    )

    assert len(result.ranked_history) == 4
    assert len(result.tournament_history) == 4

    assert [
        stats.generation_number for stats in result.ranked_history
    ] == [1, 2, 3, 4]

    assert [
        stats.generation_number for stats in result.tournament_history
    ] == [1, 2, 3, 4]


def test_both_strategies_start_with_identical_population_statistics():
    result = compare_selection_strategies(
        initial_agents=create_agents(),
        generations=3,
        seed=42,
    )

    assert result.ranked_history[0] == result.tournament_history[0]


def test_comparison_is_reproducible_with_same_seed():
    first_result = compare_selection_strategies(
        initial_agents=create_agents(),
        generations=4,
        seed=42,
    )

    second_result = compare_selection_strategies(
        initial_agents=create_agents(),
        generations=4,
        seed=42,
    )

    assert first_result == second_result


def test_comparison_does_not_modify_original_agents():
    agents = create_agents()

    original_state = [
        (
            agent.energy,
            agent.resources_collected,
            agent.survival_time,
            agent.age,
            agent.alive,
        )
        for agent in agents
    ]

    compare_selection_strategies(
        initial_agents=agents,
        generations=3,
        seed=42,
    )

    current_state = [
        (
            agent.energy,
            agent.resources_collected,
            agent.survival_time,
            agent.age,
            agent.alive,
        )
        for agent in agents
    ]

    assert current_state == original_state


def test_population_copies_are_independent():
    original_agents = create_agents()
    copied_agents = _copy_population(original_agents)

    assert len(copied_agents) == len(original_agents)

    for original, copied in zip(original_agents, copied_agents):
        assert copied is not original
        assert copied.position == original.position
        assert copied.velocity == original.velocity
        assert copied.energy == original.energy
        assert copied.resources_collected == original.resources_collected

    original_energy = original_agents[0].energy
    copied_agents[0].energy -= 10

    assert original_agents[0].energy == original_energy


def test_comparison_handles_empty_population():
    result = compare_selection_strategies(
        initial_agents=[],
        generations=2,
        seed=42,
    )

    assert len(result.ranked_history) == 2
    assert len(result.tournament_history) == 2

    for history in (result.ranked_history, result.tournament_history):
        for stats in history:
            assert stats.total_agents == 0
            assert stats.living_agents == 0
            assert stats.dead_agents == 0


@pytest.mark.parametrize("generations", [0, -1])
def test_comparison_rejects_invalid_generation_count(generations):
    with pytest.raises(ValueError):
        compare_selection_strategies(
            initial_agents=create_agents(),
            generations=generations,
        )

def test_comparison_runs_actual_simulation_episodes():
    result = compare_selection_strategies(
        initial_agents=create_agents(),
        generations=2,
        episode_duration=1.0,
        seed=42,
    )

    first_generation = result.ranked_history[0]

    # Every starting agent survives the one-second episode.
    assert first_generation.living_agents == 4
    assert first_generation.dead_agents == 0

    # Each agent gains one second of survival time.
    # Initial average fitness is 28.75; each agent gains one second.
    assert first_generation.average_fitness == pytest.approx(29.75)


def test_both_strategies_run_identical_episode_durations():
    result = compare_selection_strategies(
        initial_agents=create_agents(),
        generations=2,
        episode_duration=1.0,
        seed=42,
    )

    assert result.ranked_history[0] == result.tournament_history[0]


@pytest.mark.parametrize("episode_duration", [0, -1])
def test_comparison_rejects_invalid_episode_duration(episode_duration):
    with pytest.raises(ValueError):
        compare_selection_strategies(
            initial_agents=create_agents(),
            generations=2,
            episode_duration=episode_duration,
        )
