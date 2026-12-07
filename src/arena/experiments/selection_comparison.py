
import random
from dataclasses import dataclass

from arena.agents.agent import Agent
from arena.analytics.population import PopulationStatistics
from arena.evolution.fitness import FitnessEvaluator
from arena.evolution.reproduction import ReproductionManager
from arena.evolution.selection import (
    SelectionManager,
    TournamentSelectionManager,
)
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop


@dataclass(frozen=True)
class SelectionComparisonResult:
    """Store the generation histories of two selection strategies."""

    ranked_history: list[PopulationStatistics]
    tournament_history: list[PopulationStatistics]


def _copy_population(agents: list[Agent]) -> list[Agent]:
    """Create independent copies of the starting agents."""
    return [
        Agent(
            position=agent.position,
            velocity=agent.velocity,
            radius=agent.radius,
            resources_collected=agent.resources_collected,
            energy=agent.energy,
            max_energy=agent.max_energy,
            alive=agent.alive,
            survival_time=agent.survival_time,
            age=agent.age,
            max_lifespan=agent.max_lifespan,
        )
        for agent in agents
    ]


def compare_selection_strategies(
    initial_agents: list[Agent],
    generations: int,
    selection_ratio: float = 0.5,
    tournament_size: int = 3,
    seed: int = 42,
    episode_duration: float = 10.0,
    fixed_delta_time: float = 1.0 / 60.0,
) -> SelectionComparisonResult:
    """Compare selection strategies through autonomous simulation episodes."""
    if generations < 1:
        raise ValueError("Generations must be at least one.")

    if episode_duration <= 0:
        raise ValueError("Episode duration must be greater than zero.")

    if fixed_delta_time <= 0:
        raise ValueError("Fixed delta time must be greater than zero.")

    evaluator = FitnessEvaluator()
    reproduction_manager = ReproductionManager()

    ranked_simulation = Simulation(
        agents=_copy_population(initial_agents),
        seed=seed,
        fitness_evaluator=evaluator,
        reproduction_manager=reproduction_manager,
        selection_manager=SelectionManager(
            selection_ratio=selection_ratio,
        ),
    )

    tournament_simulation = Simulation(
        agents=_copy_population(initial_agents),
        seed=seed,
        fitness_evaluator=evaluator,
        reproduction_manager=reproduction_manager,
        selection_manager=TournamentSelectionManager(
            selection_ratio=selection_ratio,
            tournament_size=tournament_size,
            rng=random.Random(seed),
        ),
    )

    ranked_loop = SimulationLoop(
        simulation=ranked_simulation,
        fixed_delta_time=fixed_delta_time,
        autonomous=True,
    )

    tournament_loop = SimulationLoop(
        simulation=tournament_simulation,
        fixed_delta_time=fixed_delta_time,
        autonomous=True,
    )

    ranked_history = []
    tournament_history = []

    for _ in range(generations):
        ranked_loop.advance(episode_duration)
        tournament_loop.advance(episode_duration)

        ranked_snapshot, _ = ranked_simulation.run_generation_cycle()
        tournament_snapshot, _ = tournament_simulation.run_generation_cycle()

        ranked_history.append(ranked_snapshot)
        tournament_history.append(tournament_snapshot)

    return SelectionComparisonResult(
        ranked_history=ranked_history,
        tournament_history=tournament_history,
    )
