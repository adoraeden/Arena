
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

import numpy as np

from arena.agents.agent import Agent
from arena.agents.decision import RuleBasedPolicy
from arena.core.vector import Vector2D
from arena.experiments.imitation_dataset import (
    create_imitation_episode_scenarios,
)
from arena.intelligence.genome import NeuralNetworkGenome
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop

EXPECTED_ARCHITECTURE = (11, 16, 4)


@dataclass(frozen=True)
class EpisodeMetrics:
    """Store the results of one policy's simulation episode."""

    initial_agents: int
    survivors: int
    survival_rate: float
    total_resources_collected: float
    average_resources_per_agent: float
    average_survival_time: float
    average_final_energy: float
    average_fitness: float


def load_imitation_genome(
    checkpoint_path: Path,
) -> NeuralNetworkGenome:
    """Load and validate the trained imitation-learning checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Imitation checkpoint not found: {checkpoint_path}"
        )

    with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
        input_size = int(checkpoint["input_size"])
        hidden_size = int(checkpoint["hidden_size"])
        output_size = int(checkpoint["output_size"])
        parameters = checkpoint["parameters"].copy()

    architecture = (input_size, hidden_size, output_size)

    if architecture != EXPECTED_ARCHITECTURE:
        raise ValueError(
            f"Expected architecture {EXPECTED_ARCHITECTURE}, "
            f"received {architecture}."
        )

    return NeuralNetworkGenome(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=output_size,
        parameters=parameters,
    )


def _copy_agent(
    agent: Agent,
    genome: NeuralNetworkGenome | None,
) -> Agent:
    """Create an independent agent with the same starting state."""
    copied_genome = None

    if genome is not None:
        copied_genome = NeuralNetworkGenome(
            input_size=genome.input_size,
            hidden_size=genome.hidden_size,
            output_size=genome.output_size,
            parameters=genome.parameters.copy(),
        )

    return Agent(
        position=Vector2D(agent.position.x, agent.position.y),
        velocity=Vector2D(agent.velocity.x, agent.velocity.y),
        radius=agent.radius,
        resources_collected=agent.resources_collected,
        energy=agent.energy,
        max_energy=agent.max_energy,
        alive=agent.alive,
        survival_time=agent.survival_time,
        age=agent.age,
        max_lifespan=agent.max_lifespan,
        genome=copied_genome,
    )


def _copy_resource(resource: Resource) -> Resource:
    """Create an independent resource with the same starting state."""
    return Resource(
        position=Vector2D(resource.position.x, resource.position.y),
        quantity=resource.quantity,
        radius=resource.radius,
        max_quantity=resource.max_quantity,
        regeneration_rate=resource.regeneration_rate,
        time_since_depletion=resource.time_since_depletion,
        regeneration_elapsed=resource.regeneration_elapsed,
        last_regeneration_duration=resource.last_regeneration_duration,
    )


def _run_episode(
    initial_agents: list[Agent],
    initial_resources: list[Resource],
    genome: NeuralNetworkGenome | None,
    episode_duration: float,
    fixed_delta_time: float,
    seed: int,
) -> EpisodeMetrics:
    """Run one independent simulation episode for a policy."""
    agents = [
        _copy_agent(agent, genome)
        for agent in initial_agents
    ]

    resources = [
        _copy_resource(resource)
        for resource in initial_resources
    ]

    simulation = Simulation(
        agents=agents,
        resources=resources,
        seed=seed,
        decision_system=RuleBasedPolicy(),
    )

    loop = SimulationLoop(
        simulation=simulation,
        fixed_delta_time=fixed_delta_time,
        autonomous=True,
    )

    loop.advance(episode_duration)

    # Include both surviving and archived dead agents.
    completed_agents = [
        *simulation.agents,
        *simulation.dead_agents,
    ]

    agent_count = len(completed_agents)

    if agent_count == 0:
        raise RuntimeError("Simulation episode ended without agents.")

    survivors = simulation.surviving_agent_count

    total_resources = sum(
        agent.resources_collected
        for agent in completed_agents
    )

    average_survival = fmean(
        agent.survival_time
        for agent in completed_agents
    )

    average_energy = fmean(
        agent.energy
        for agent in completed_agents
    )

    fitness_scores = [
        simulation.fitness_evaluator.evaluate(agent)
        for agent in completed_agents
    ]

    return EpisodeMetrics(
        initial_agents=agent_count,
        survivors=survivors,
        survival_rate=survivors / agent_count,
        total_resources_collected=total_resources,
        average_resources_per_agent=total_resources / agent_count,
        average_survival_time=average_survival,
        average_final_energy=average_energy,
        average_fitness=fmean(fitness_scores),
    )


def _summarize_episodes(
    episodes: list[EpisodeMetrics],
) -> dict:
    """Calculate average performance across independent episodes."""
    return {
        "episode_count": len(episodes),
        "agents_per_episode": episodes[0].initial_agents,
        "average_survivors": fmean(
            episode.survivors for episode in episodes
        ),
        "average_survival_rate": fmean(
            episode.survival_rate for episode in episodes
        ),
        "average_resources_per_agent": fmean(
            episode.average_resources_per_agent
            for episode in episodes
        ),
        "average_survival_time": fmean(
            episode.average_survival_time for episode in episodes
        ),
        "average_final_energy": fmean(
            episode.average_final_energy for episode in episodes
        ),
        "average_fitness": fmean(
            episode.average_fitness for episode in episodes
        ),
    }


def evaluate_imitation_policy(
    checkpoint_path: Path,
    episode_count: int = 10,
    agents_per_episode: int = 5,
    resources_per_episode: int = 3,
    episode_duration: float = 10.0,
    fixed_delta_time: float = 1.0 / 60.0,
    seed: int = 42,
) -> dict:
    """Compare a trained imitation policy against the rule-based teacher."""
    if episode_duration <= 0:
        raise ValueError("Episode duration must be greater than zero.")

    if fixed_delta_time <= 0:
        raise ValueError("Fixed delta time must be greater than zero.")

    genome = load_imitation_genome(checkpoint_path)

    scenarios = create_imitation_episode_scenarios(
        episode_count=episode_count,
        agents_per_episode=agents_per_episode,
        resources_per_episode=resources_per_episode,
        seed=seed,
    )

    rule_based_results = []
    imitation_results = []

    for episode_index, (agents, resources) in enumerate(scenarios):
        episode_seed = seed + episode_index + 1_000

        # Both policies receive independent copies of identical starting states.
        rule_based_results.append(
            _run_episode(
                initial_agents=agents,
                initial_resources=resources,
                genome=None,
                episode_duration=episode_duration,
                fixed_delta_time=fixed_delta_time,
                seed=episode_seed,
            )
        )

        imitation_results.append(
            _run_episode(
                initial_agents=agents,
                initial_resources=resources,
                genome=genome,
                episode_duration=episode_duration,
                fixed_delta_time=fixed_delta_time,
                seed=episode_seed,
            )
        )

    return {
        "experiment": "M83 - Imitation Policy Simulation Evaluation",
        "checkpoint": str(checkpoint_path),
        "architecture": list(EXPECTED_ARCHITECTURE),
        "configuration": {
            "seed": seed,
            "episode_count": episode_count,
            "agents_per_episode": agents_per_episode,
            "resources_per_episode": resources_per_episode,
            "episode_duration": episode_duration,
            "fixed_delta_time": fixed_delta_time,
        },
        "rule_based": {
            "summary": _summarize_episodes(rule_based_results),
            "episodes": [
                asdict(result) for result in rule_based_results
            ],
        },
        "imitation_neural": {
            "summary": _summarize_episodes(imitation_results),
            "episodes": [
                asdict(result) for result in imitation_results
            ],
        },
    }
