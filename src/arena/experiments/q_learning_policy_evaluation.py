
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from statistics import fmean

from arena.agents.agent import Agent
from arena.agents.decision import DecisionType
from arena.core.vector import Vector2D
from arena.experiments.imitation_dataset import (
    create_imitation_episode_scenarios,
)
from arena.experiments.q_learning_experiment import (
    create_q_learning_decision,
)
from arena.intelligence.checkpoint import load_q_learning_checkpoint
from arena.intelligence.reinforcement_learning import (
    QLearning,
    RewardCalculator,
    StateEncoder,
)
from arena.resources.resource import Resource
from arena.resources.spawner import ResourceSpawner
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop
from arena.simulation.world import WorldBounds


@dataclass(frozen=True)
class FrozenQLearningEpisodeResult:
    """Record one episode of frozen Q-learning policy evaluation."""

    episode_number: int
    steps_completed: int
    total_reward: float
    resources_collected: float
    survival_time: float
    final_energy: float
    agent_survived: bool
    terminated: bool
    unique_states_encountered: int
    known_training_states_encountered: int
    unseen_states_encountered: int
    action_counts: dict[str, int]


def _copy_agent(agent: Agent) -> Agent:
    """Create an independent copy of an initial agent."""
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
    )


def _copy_resource(resource: Resource) -> Resource:
    """Create an independent copy of an initial resource."""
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


def _run_frozen_episode(
    simulation: Simulation,
    agent: Agent,
    learner: QLearning,
    episode_number: int,
    episode_steps: int,
    fixed_delta_time: float,
    known_training_states: set,
    encoder: StateEncoder,
    calculator: RewardCalculator,
) -> FrozenQLearningEpisodeResult:
    """Run one episode without exploration or Q-table updates."""
    loop = SimulationLoop(
        simulation=simulation,
        fixed_delta_time=fixed_delta_time,
        autonomous=False,
    )

    initial_resources = agent.resources_collected
    initial_survival_time = agent.survival_time

    total_reward = 0.0
    steps_completed = 0

    visited_states = set()
    known_states_visited = set()
    action_counts = {action.value: 0 for action in DecisionType}

    for _ in range(episode_steps):
        if not agent.alive:
            break

        perception = simulation.observe_agent(agent)
        state = encoder.encode(perception)

        visited_states.add(state)

        if state in known_training_states:
            known_states_visited.add(state)

        # Greedy selection: use the learned values without exploration.
        action = learner.select_greedy_action(state)
        action_counts[action.value] += 1

        decision = create_q_learning_decision(
            action,
            perception,
            boundary_threshold=encoder.boundary_danger_threshold,
        )

        previous_resources = agent.resources_collected
        previous_survival_time = agent.survival_time
        was_alive = agent.alive

        simulation.action_executor.execute(agent, decision)
        updates = loop.advance(fixed_delta_time)

        if updates != 1:
            raise RuntimeError(
                "Expected exactly one simulation update per evaluation step."
            )

        reward = calculator.calculate(
            previous_resources=previous_resources,
            current_resources=agent.resources_collected,
            previous_survival_time=previous_survival_time,
            current_survival_time=agent.survival_time,
            was_alive=was_alive,
            is_alive=agent.alive,
        )

        total_reward += reward
        steps_completed += 1

    unseen_states = visited_states - known_training_states

    return FrozenQLearningEpisodeResult(
        episode_number=episode_number,
        steps_completed=steps_completed,
        total_reward=total_reward,
        resources_collected=(
            agent.resources_collected - initial_resources
        ),
        survival_time=agent.survival_time - initial_survival_time,
        final_energy=agent.energy,
        agent_survived=agent.alive,
        terminated=not agent.alive,
        unique_states_encountered=len(visited_states),
        known_training_states_encountered=len(known_states_visited),
        unseen_states_encountered=len(unseen_states),
        action_counts=action_counts,
    )


def _summarize_episodes(
    episodes: list[FrozenQLearningEpisodeResult],
) -> dict:
    """Calculate average evaluation performance across episodes."""
    total_action_counts = {
        action.value: sum(
            episode.action_counts[action.value]
            for episode in episodes
        )
        for action in DecisionType
    }

    return {
        "episode_count": len(episodes),
        "mean_total_reward": fmean(
            episode.total_reward for episode in episodes
        ),
        "mean_resources_collected": fmean(
            episode.resources_collected for episode in episodes
        ),
        "mean_survival_time": fmean(
            episode.survival_time for episode in episodes
        ),
        "mean_final_energy": fmean(
            episode.final_energy for episode in episodes
        ),
        "survival_rate": fmean(
            float(episode.agent_survived) for episode in episodes
        ),
        "termination_rate": fmean(
            float(episode.terminated) for episode in episodes
        ),
        "mean_steps_completed": fmean(
            episode.steps_completed for episode in episodes
        ),
        "mean_unique_states_encountered": fmean(
            episode.unique_states_encountered for episode in episodes
        ),
        "mean_known_training_states_encountered": fmean(
            episode.known_training_states_encountered
            for episode in episodes
        ),
        "mean_unseen_states_encountered": fmean(
            episode.unseen_states_encountered
            for episode in episodes
        ),
        "total_action_counts": total_action_counts,
    }


def evaluate_q_learning_policy(
    checkpoint_path: str | Path,
    episode_count: int = 10,
    agents_per_episode: int = 1,
    resources_per_episode: int = 3,
    episode_steps: int = 600,
    fixed_delta_time: float = 1.0 / 60.0,
    seed: int = 2027,
) -> dict:
    """Evaluate a saved Q-learning policy without modifying its Q-table."""
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Q-learning checkpoint not found: {checkpoint_path}"
        )

    for name, value in (
        ("Episode count", episode_count),
        ("Agents per episode", agents_per_episode),
        ("Episode steps", episode_steps),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer.")

    if (
        isinstance(resources_per_episode, bool)
        or not isinstance(resources_per_episode, int)
        or resources_per_episode < 0
    ):
        raise ValueError("Resources per episode must be non-negative.")

    if (
        isinstance(fixed_delta_time, bool)
        or not isinstance(fixed_delta_time, (int, float))
        or not isfinite(fixed_delta_time)
        or fixed_delta_time <= 0
    ):
        raise ValueError("Fixed delta time must be finite and positive.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Evaluation seed must be an integer.")

    loaded = load_q_learning_checkpoint(checkpoint_path)
    learner = loaded.learner

    # Record the original learned state and RNG state for integrity checks.
    original_q_table = learner.q_table.get_entries()
    original_rng_state = learner.rng.getstate()
    known_training_states = set(original_q_table)

    encoder = StateEncoder()
    calculator = RewardCalculator()

    # All checkpoints evaluated with the same seed receive identical
    # initial agent positions and resource positions.
    scenarios = create_imitation_episode_scenarios(
        episode_count=episode_count,
        agents_per_episode=agents_per_episode,
        resources_per_episode=resources_per_episode,
        seed=seed,
    )

    episode_results = []
    world = WorldBounds()

    for episode_index, (initial_agents, initial_resources) in enumerate(
        scenarios
    ):
        episode_seed = seed + episode_index + 1_000

        agents = [
            _copy_agent(agent)
            for agent in initial_agents
        ]
        resources = [
            _copy_resource(resource)
            for resource in initial_resources
        ]

        # Match the training setup: no automatic resource spawning.
        resource_spawner = ResourceSpawner(
            world=world,
            max_active_resources=0,
            seed=episode_seed,
        )

        simulation = Simulation(
            agents=agents,
            resources=resources,
            seed=episode_seed,
            world=world,
            resource_spawner=resource_spawner,
        )

        result = _run_frozen_episode(
            simulation=simulation,
            agent=agents[0],
            learner=learner,
            episode_number=episode_index + 1,
            episode_steps=episode_steps,
            fixed_delta_time=fixed_delta_time,
            known_training_states=known_training_states,
            encoder=encoder,
            calculator=calculator,
        )

        episode_results.append(result)

    q_table_unchanged = (
        learner.q_table.get_entries() == original_q_table
    )
    rng_unchanged = learner.rng.getstate() == original_rng_state

    return {
        "experiment": "M87 - Frozen Q-Learning Policy Evaluation",
        "checkpoint": str(checkpoint_path),
        "training_seed": learner.seed,
        "checkpoint_metadata": loaded.metadata,
        "policy": {
            "action_selection": "greedy",
            "learning_during_evaluation": False,
            "exploration_during_evaluation": False,
        },
        "configuration": {
            "evaluation_seed": seed,
            "episode_count": episode_count,
            "agents_per_episode": agents_per_episode,
            "resources_per_episode": resources_per_episode,
            "episode_steps": episode_steps,
            "fixed_delta_time": fixed_delta_time,
            "episode_duration_seconds": (
                episode_steps * fixed_delta_time
            ),
        },
        "q_table": {
            "stored_states_before_evaluation": len(original_q_table),
            "stored_state_action_values": sum(
                len(values) for values in original_q_table.values()
            ),
        },
        "integrity": {
            "q_table_unchanged": q_table_unchanged,
            "learner_rng_unchanged": rng_unchanged,
        },
        "summary": _summarize_episodes(episode_results),
        "episodes": [
            asdict(result) for result in episode_results
        ],
    }
