from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import fmean, median, stdev
from typing import Any

import numpy as np

from arena.agents.agent import Agent
from arena.agents.decision import DecisionType, RuleBasedPolicy
from arena.core.vector import Vector2D
from arena.experiments.imitation_dataset import (
    create_imitation_episode_scenarios,
)
from arena.experiments.imitation_policy_evaluation import (
    load_imitation_genome,
)
from arena.experiments.q_learning_experiment import (
    create_q_learning_decision,
)
from arena.intelligence.checkpoint import load_q_learning_checkpoint
from arena.intelligence.genome import NeuralNetworkGenome
from arena.intelligence.reinforcement_learning import (
    QLearning,
    RewardCalculator,
    StateEncoder,
)
from arena.resources.resource import Resource
from arena.resources.spawner import ResourceSpawner
from arena.simulation.engine import Simulation
from arena.simulation.world import WorldBounds

DEFAULT_SCENARIO_SEEDS = (31027, 31028, 31029, 31030, 31031)
DEFAULT_Q_LEARNING_SEEDS = (42, 123, 7, 99, 2026)


@dataclass(frozen=True)
class EvaluationScenario:
    """Hold one reproducibly generated starting scenario."""

    scenario_id: str
    scenario_seed: int
    episode_index: int
    agents: list[Agent]
    resources: list[Resource]
    fingerprint: str


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a checkpoint file."""
    digest = hashlib.sha256()

    with path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _copy_agent(
    agent: Agent,
    genome: NeuralNetworkGenome | None = None,
) -> Agent:
    """Copy the state of one scenario agent and optionally attach a genome."""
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
    """Copy a resource without sharing mutable state with another run."""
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


def _scenario_fingerprint(
    agents: list[Agent],
    resources: list[Resource],
) -> str:
    """Hash the relevant initial agent and resource state."""
    payload = {
        "agents": [
            {
                "position": [agent.position.x, agent.position.y],
                "velocity": [agent.velocity.x, agent.velocity.y],
                "radius": agent.radius,
                "resources_collected": agent.resources_collected,
                "energy": agent.energy,
                "max_energy": agent.max_energy,
                "alive": agent.alive,
                "survival_time": agent.survival_time,
                "age": agent.age,
                "max_lifespan": agent.max_lifespan,
            }
            for agent in agents
        ],
        "resources": [
            {
                "position": [resource.position.x, resource.position.y],
                "quantity": resource.quantity,
                "radius": resource.radius,
                "max_quantity": resource.max_quantity,
                "regeneration_rate": resource.regeneration_rate,
                "time_since_depletion": resource.time_since_depletion,
                "regeneration_elapsed": resource.regeneration_elapsed,
                "last_regeneration_duration": (
                    resource.last_regeneration_duration
                ),
            }
            for resource in resources
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def create_reference_scenario_bank(
    scenario_seeds: tuple[int, ...] = DEFAULT_SCENARIO_SEEDS,
    episodes_per_seed: int = 10,
    resources_per_episode: int = 3,
) -> list[EvaluationScenario]:
    """Create the same deterministic, single-agent scenario bank for every policy."""
    if not scenario_seeds:
        raise ValueError("At least one scenario seed is required.")

    if len(set(scenario_seeds)) != len(scenario_seeds):
        raise ValueError("Scenario seeds must be unique.")

    for seed in scenario_seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("Scenario seeds must be integers.")

    if (
        isinstance(episodes_per_seed, bool)
        or not isinstance(episodes_per_seed, int)
        or episodes_per_seed <= 0
    ):
        raise ValueError("Episodes per seed must be a positive integer.")

    if (
        isinstance(resources_per_episode, bool)
        or not isinstance(resources_per_episode, int)
        or resources_per_episode < 0
    ):
        raise ValueError("Resources per episode must be a non-negative integer.")

    scenarios = []

    for seed in scenario_seeds:
        generated = create_imitation_episode_scenarios(
            episode_count=episodes_per_seed,
            agents_per_episode=1,
            resources_per_episode=resources_per_episode,
            seed=seed,
        )

        for episode_index, (agents, resources) in enumerate(generated, start=1):
            fingerprint = _scenario_fingerprint(agents, resources)
            scenarios.append(
                EvaluationScenario(
                    scenario_id=f"{seed}:{episode_index:02d}",
                    scenario_seed=seed,
                    episode_index=episode_index,
                    agents=agents,
                    resources=resources,
                    fingerprint=fingerprint,
                )
            )

    return scenarios


def _summarize_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate descriptive statistics for one policy's episode results."""
    resource_values = [
        float(episode["resources_collected"])
        for episode in episodes
    ]
    action_counts = {
        action.value: sum(
            int(episode["action_counts"][action.value])
            for episode in episodes
        )
        for action in DecisionType
    }

    total_steps = sum(action_counts.values())
    action_proportions = {
        action: count / total_steps if total_steps else 0.0
        for action, count in action_counts.items()
    }

    return {
        "episode_count": len(episodes),
        "mean_resources_collected": fmean(resource_values),
        "sample_std_resources_collected": (
            stdev(resource_values) if len(resource_values) > 1 else 0.0
        ),
        "median_resources_collected": median(resource_values),
        "minimum_resources_collected": min(resource_values),
        "maximum_resources_collected": max(resource_values),
        "mean_total_reward": fmean(
            float(episode["total_reward"]) for episode in episodes
        ),
        "mean_survival_time": fmean(
            float(episode["survival_time"]) for episode in episodes
        ),
        "survival_rate": fmean(
            float(episode["agent_survived"]) for episode in episodes
        ),
        "mean_final_energy": fmean(
            float(episode["final_energy"]) for episode in episodes
        ),
        "total_action_counts": action_counts,
        "action_proportions": action_proportions,
    }


def _evaluate_episode(
    scenario: EvaluationScenario,
    genome: NeuralNetworkGenome | None,
    learner: QLearning | None,
    episode_steps: int,
    fixed_delta_time: float,
) -> dict[str, Any]:
    """Run one frozen policy on an independent copy of one scenario."""
    world = WorldBounds()
    agents = [_copy_agent(agent, genome=genome) for agent in scenario.agents]
    resources = [_copy_resource(resource) for resource in scenario.resources]
    episode_seed = scenario.scenario_seed + scenario.episode_index + 1_000

    simulation = Simulation(
        agents=agents,
        resources=resources,
        seed=episode_seed,
        world=world,
        resource_spawner=ResourceSpawner(
            world=world,
            max_active_resources=0,
            seed=episode_seed,
        ),
        decision_system=RuleBasedPolicy(),
    )
    agent = agents[0]
    encoder = StateEncoder()
    reward_calculator = RewardCalculator()
    action_counts = {action.value: 0 for action in DecisionType}
    visited_states = set()
    total_reward = 0.0
    initial_resources = agent.resources_collected
    initial_survival_time = agent.survival_time
    steps_completed = 0

    for _ in range(episode_steps):
        if not agent.alive:
            break

        perception = simulation.observe_agent(agent)

        if learner is not None:
            state = encoder.encode(perception)
            visited_states.add(state)
            action = learner.select_greedy_action(state)
            decision = create_q_learning_decision(
                action,
                perception,
                boundary_threshold=encoder.boundary_danger_threshold,
            )
        else:
            decision = simulation.decide_agent(agent)

        action_counts[decision.action.value] += 1

        previous_resources = agent.resources_collected
        previous_survival_time = agent.survival_time
        was_alive = agent.alive

        simulation.action_executor.execute(agent, decision)
        simulation.update(fixed_delta_time)

        reward = reward_calculator.calculate(
            previous_resources=previous_resources,
            current_resources=agent.resources_collected,
            previous_survival_time=previous_survival_time,
            current_survival_time=agent.survival_time,
            was_alive=was_alive,
            is_alive=agent.alive,
        )
        total_reward += reward
        steps_completed += 1

    result = {
        "scenario_id": scenario.scenario_id,
        "scenario_seed": scenario.scenario_seed,
        "episode_index": scenario.episode_index,
        "scenario_fingerprint": scenario.fingerprint,
        "steps_completed": steps_completed,
        "resources_collected": (
            agent.resources_collected - initial_resources
        ),
        "total_reward": total_reward,
        "survival_time": agent.survival_time - initial_survival_time,
        "final_energy": agent.energy,
        "agent_survived": agent.alive,
        "action_counts": action_counts,
        "action_proportions": {
            action: count / steps_completed if steps_completed else 0.0
            for action, count in action_counts.items()
        },
    }

    if learner is not None:
        known_states = set(learner.q_table.get_entries())
        result["unique_states_encountered"] = len(visited_states)
        result["known_training_states_encountered"] = len(
            visited_states.intersection(known_states)
        )
        result["unseen_states_encountered"] = len(
            visited_states.difference(known_states)
        )

    return result


def evaluate_matched_policies(
    imitation_checkpoint_path: str | Path,
    q_learning_checkpoint_paths: dict[int, str | Path],
    scenario_seeds: tuple[int, ...] = DEFAULT_SCENARIO_SEEDS,
    episodes_per_seed: int = 10,
    resources_per_episode: int = 3,
    episode_steps: int = 600,
    fixed_delta_time: float = 1.0 / 60.0,
    run_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate frozen rule-based, imitation, and Q-learning policies.

    Every policy receives an independent copy of each shared starting scenario.
    """
    if (
        isinstance(episode_steps, bool)
        or not isinstance(episode_steps, int)
        or episode_steps <= 0
    ):
        raise ValueError("Episode steps must be a positive integer.")

    if (
        isinstance(fixed_delta_time, bool)
        or not isinstance(fixed_delta_time, (int, float))
        or not isfinite(fixed_delta_time)
        or fixed_delta_time <= 0
    ):
        raise ValueError("Fixed delta time must be positive.")

    if not q_learning_checkpoint_paths:
        raise ValueError("At least one Q-learning checkpoint is required.")

    for seed in q_learning_checkpoint_paths:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("Q-learning checkpoint keys must be integer seeds.")

    imitation_path = Path(imitation_checkpoint_path)
    if not imitation_path.exists():
        raise FileNotFoundError(
            f"Imitation checkpoint not found: {imitation_path}"
        )

    # Load and validate every checkpoint before starting any simulation.
    imitation_genome = load_imitation_genome(imitation_path)
    if not np.all(np.isfinite(imitation_genome.parameters)):
        raise ValueError("Imitation checkpoint parameters must be finite.")

    imitation_hash_before = _sha256_file(imitation_path)
    imitation_parameters_before = imitation_genome.parameters.copy()

    loaded_learners: dict[int, QLearning] = {}
    q_checkpoint_hashes: dict[int, str] = {}
    q_checkpoint_metadata: dict[int, dict[str, Any]] = {}
    q_integrity_before: dict[int, tuple[dict, object]] = {}

    for training_seed, checkpoint_path_value in sorted(
        q_learning_checkpoint_paths.items()
    ):
        checkpoint_path = Path(checkpoint_path_value)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Q-learning checkpoint not found: {checkpoint_path}"
            )

        loaded = load_q_learning_checkpoint(checkpoint_path)
        learner = loaded.learner

        if learner.seed != training_seed:
            raise ValueError(
                f"Q-learning checkpoint seed mismatch for {checkpoint_path}: "
                f"expected {training_seed}, received {learner.seed}."
            )

        metadata_seed = loaded.metadata.get("training_seed")
        if metadata_seed is not None and metadata_seed != training_seed:
            raise ValueError(
                f"Checkpoint metadata seed mismatch for {checkpoint_path}."
            )

        loaded_learners[training_seed] = learner
        q_checkpoint_hashes[training_seed] = _sha256_file(checkpoint_path)
        q_checkpoint_metadata[training_seed] = loaded.metadata
        q_integrity_before[training_seed] = (
            learner.q_table.get_entries(),
            learner.rng.getstate(),
        )

    scenarios = create_reference_scenario_bank(
        scenario_seeds=scenario_seeds,
        episodes_per_seed=episodes_per_seed,
        resources_per_episode=resources_per_episode,
    )

    policy_definitions: dict[str, dict[str, Any]] = {
        "rule_based": {
            "policy_type": "rule_based",
            "training_exposure": "Hand-authored policy; no training checkpoint.",
            "genome": None,
            "learner": None,
        },
        "imitation_xavier_seed_42": {
            "policy_type": "imitation_learning",
            "training_exposure": (
                "One fixed Xavier-initialized 11-16-4 checkpoint from M83."
            ),
            "genome": imitation_genome,
            "learner": None,
        },
    }

    for training_seed, learner in sorted(loaded_learners.items()):
        policy_id = f"q_learning_seed_{training_seed}"
        policy_definitions[policy_id] = {
            "policy_type": "tabular_q_learning",
            "training_exposure": (
                "One independently trained M87 Q-table checkpoint."
            ),
            "genome": None,
            "learner": learner,
            "training_seed": training_seed,
            "checkpoint_metadata": q_checkpoint_metadata[training_seed],
        }

    policy_results: dict[str, dict[str, Any]] = {}

    for policy_id, definition in policy_definitions.items():
        episodes = [
            _evaluate_episode(
                scenario=scenario,
                genome=definition["genome"],
                learner=definition["learner"],
                episode_steps=episode_steps,
                fixed_delta_time=float(fixed_delta_time),
            )
            for scenario in scenarios
        ]

        policy_results[policy_id] = {
            "policy_type": definition["policy_type"],
            "training_exposure": definition["training_exposure"],
            "training_seed": definition.get("training_seed"),
            "checkpoint_metadata": definition.get("checkpoint_metadata"),
            "episodes": episodes,
            "summary": _summarize_episodes(episodes),
        }

    # Compare each policy against the rule-based result from the same scenario.
    rule_based_by_scenario = {
        episode["scenario_id"]: episode["resources_collected"]
        for episode in policy_results["rule_based"]["episodes"]
    }

    for policy_id, result in policy_results.items():
        differences = [
            {
                "scenario_id": episode["scenario_id"],
                "difference_vs_rule_based": (
                    episode["resources_collected"]
                    - rule_based_by_scenario[episode["scenario_id"]]
                ),
            }
            for episode in result["episodes"]
        ]
        difference_values = [
            item["difference_vs_rule_based"] for item in differences
        ]
        result["paired_resource_differences_vs_rule_based"] = differences
        result["summary"]["mean_paired_resource_difference_vs_rule_based"] = (
            fmean(difference_values)
        )
        result["summary"]["sample_std_paired_resource_difference_vs_rule_based"] = (
            stdev(difference_values) if len(difference_values) > 1 else 0.0
        )

    for policy_id, result in policy_results.items():
        by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for episode in result["episodes"]:
            by_seed[episode["scenario_seed"]].append(episode)
        result["scenario_seed_summaries"] = {
            str(seed): _summarize_episodes(seed_episodes)
            for seed, seed_episodes in sorted(by_seed.items())
        }

    # Verify that evaluation did not modify learned checkpoint state.
    imitation_hash_after = _sha256_file(imitation_path)
    imitation_parameters_unchanged = np.array_equal(
        imitation_genome.parameters,
        imitation_parameters_before,
    )
    imitation_file_unchanged = imitation_hash_before == imitation_hash_after

    q_integrity = {}
    for training_seed, learner in loaded_learners.items():
        checkpoint_path = Path(q_learning_checkpoint_paths[training_seed])
        original_table, original_rng_state = q_integrity_before[training_seed]
        table_unchanged = (
            learner.q_table.get_entries() == original_table
        )
        rng_unchanged = learner.rng.getstate() == original_rng_state
        file_unchanged = (
            _sha256_file(checkpoint_path)
            == q_checkpoint_hashes[training_seed]
        )
        q_integrity[str(training_seed)] = {
            "q_table_unchanged": table_unchanged,
            "learner_rng_unchanged": rng_unchanged,
            "checkpoint_file_unchanged": file_unchanged,
        }

    integrity = {
        "imitation_parameters_unchanged": imitation_parameters_unchanged,
        "imitation_checkpoint_file_unchanged": imitation_file_unchanged,
        "q_learning": q_integrity,
    }

    if not imitation_parameters_unchanged or not imitation_file_unchanged:
        raise RuntimeError("Imitation policy integrity check failed.")

    if any(
        not all(checks.values())
        for checks in q_integrity.values()
    ):
        raise RuntimeError("Q-learning policy integrity check failed.")

    checkpoint_manifest = {
        "imitation_xavier_seed_42": {
            "path": str(imitation_path),
            "sha256": imitation_hash_before,
            "architecture": [
                imitation_genome.input_size,
                imitation_genome.hidden_size,
                imitation_genome.output_size,
            ],
        },
        **{
            f"q_learning_seed_{seed}": {
                "path": str(q_learning_checkpoint_paths[seed]),
                "sha256": q_checkpoint_hashes[seed],
                "training_seed": seed,
                "metadata": q_checkpoint_metadata[seed],
            }
            for seed in sorted(loaded_learners)
        },
    }

    q_learning_means = [
        policy_results[f"q_learning_seed_{seed}"]["summary"][
            "mean_resources_collected"
        ]
        for seed in sorted(loaded_learners)
    ]
    q_learning_checkpoint_summary = {
        "checkpoint_count": len(q_learning_means),
        "mean_of_checkpoint_means": fmean(q_learning_means),
        "sample_std_of_checkpoint_means": (
            stdev(q_learning_means) if len(q_learning_means) > 1 else 0.0
        ),
        "checkpoint_means": {
            str(seed): policy_results[f"q_learning_seed_{seed}"]["summary"][
                "mean_resources_collected"
            ]
            for seed in sorted(loaded_learners)
        },
    }

    return {
        "experiment": "R1 - Matched Frozen Policy Reference Evaluation",
        "protocol": "docs/BASELINE_EVALUATION_PROTOCOL.md",
        "configuration": {
            "scenario_seeds": list(scenario_seeds),
            "episodes_per_seed": episodes_per_seed,
            "scenario_count": len(scenarios),
            "agents_per_episode": 1,
            "resources_per_episode": resources_per_episode,
            "resource_spawning": "disabled",
            "episode_steps": episode_steps,
            "fixed_delta_time": float(fixed_delta_time),
            "episode_duration_seconds": episode_steps * fixed_delta_time,
            "action_selection": {
                "rule_based": "deterministic rule policy",
                "imitation": "deterministic neural policy",
                "q_learning": "greedy, deterministic tie-breaking",
            },
            "learning_during_evaluation": False,
            "exploration_during_evaluation": False,
        },
        "scenario_bank": [
            {
                "scenario_id": scenario.scenario_id,
                "scenario_seed": scenario.scenario_seed,
                "episode_index": scenario.episode_index,
                "fingerprint": scenario.fingerprint,
            }
            for scenario in scenarios
        ],
        "checkpoint_manifest": checkpoint_manifest,
        "integrity": integrity,
        "q_learning_across_checkpoints": q_learning_checkpoint_summary,
        "run_provenance": run_provenance or {},
        "policies": policy_results,
    }
