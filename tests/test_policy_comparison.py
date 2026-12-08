
import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.experiments.policy_comparison import compare_agent_policies


def create_agents() -> list[Agent]:
    return [
        Agent(
            position=Vector2D(300 + index * 100, 300),
            velocity=Vector2D(0, 0),
            energy=100.0,
        )
        for index in range(4)
    ]


def test_comparison_records_requested_generations() -> None:
    result = compare_agent_policies(
        initial_agents=create_agents(),
        generations=3,
        episode_duration=0.1,
        seed=42,
    )

    assert len(result.rule_based_history) == 3
    assert len(result.random_history) == 3
    assert len(result.evolved_neural_history) == 3

    for history in (
        result.rule_based_history,
        result.random_history,
        result.evolved_neural_history,
    ):
        assert [item.generation_number for item in history] == [1, 2, 3]


def test_all_policies_start_with_same_population_conditions() -> None:
    result = compare_agent_policies(
        initial_agents=create_agents(),
        generations=1,
        episode_duration=0.1,
        seed=42,
    )

    rule_stats = result.rule_based_history[0]
    random_stats = result.random_history[0]
    neural_stats = result.evolved_neural_history[0]

    assert rule_stats.total_agents == random_stats.total_agents
    assert rule_stats.total_agents == neural_stats.total_agents

    assert rule_stats.average_fitness == pytest.approx(
        random_stats.average_fitness
    )
    assert rule_stats.average_fitness == pytest.approx(
        neural_stats.average_fitness
    )


def test_neural_population_has_genetic_diversity() -> None:
    result = compare_agent_policies(
        initial_agents=create_agents(),
        generations=1,
        episode_duration=0.1,
        seed=42,
    )

    assert result.evolved_neural_history[0].genome_diversity > 0.0


def test_non_neural_populations_have_zero_genome_diversity() -> None:
    result = compare_agent_policies(
        initial_agents=create_agents(),
        generations=2,
        episode_duration=0.1,
        seed=42,
    )

    for history in (
        result.rule_based_history,
        result.random_history,
    ):
        assert all(item.genome_diversity == 0.0 for item in history)


def test_comparison_is_reproducible_with_same_seed() -> None:
    first = compare_agent_policies(
        initial_agents=create_agents(),
        generations=3,
        episode_duration=0.1,
        seed=42,
    )

    second = compare_agent_policies(
        initial_agents=create_agents(),
        generations=3,
        episode_duration=0.1,
        seed=42,
    )

    assert first == second


def test_comparison_does_not_modify_original_agents() -> None:
    agents = create_agents()

    original_state = [
        (
            agent.position,
            agent.velocity,
            agent.energy,
            agent.alive,
            agent.genome,
        )
        for agent in agents
    ]

    compare_agent_policies(
        initial_agents=agents,
        generations=2,
        episode_duration=0.1,
        seed=42,
    )

    current_state = [
        (
            agent.position,
            agent.velocity,
            agent.energy,
            agent.alive,
            agent.genome,
        )
        for agent in agents
    ]

    assert current_state == original_state


@pytest.mark.parametrize("generations", [0, -1])
def test_comparison_rejects_invalid_generation_count(
    generations: int,
) -> None:
    with pytest.raises(ValueError):
        compare_agent_policies(
            initial_agents=create_agents(),
            generations=generations,
        )


@pytest.mark.parametrize("duration", [0, -1])
def test_comparison_rejects_invalid_episode_duration(
    duration: float,
) -> None:
    with pytest.raises(ValueError):
        compare_agent_policies(
            initial_agents=create_agents(),
            generations=1,
            episode_duration=duration,
        )


@pytest.mark.parametrize("delta_time", [0, -1])
def test_comparison_rejects_invalid_fixed_delta_time(
    delta_time: float,
) -> None:
    with pytest.raises(ValueError):
        compare_agent_policies(
            initial_agents=create_agents(),
            generations=1,
            fixed_delta_time=delta_time,
        )
