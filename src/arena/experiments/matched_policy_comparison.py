
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import numpy as np

from arena.agents.decision import DecisionType, RandomPolicy, RuleBasedPolicy
from arena.experiments.imitation_policy_evaluation import (
    load_imitation_genome,
)
from arena.experiments.matched_policy_evaluation import (
    DEFAULT_SCENARIO_SEEDS,
    _copy_agent,
    _copy_resource,
    _sha256_file,
    _summarize_episodes,
    create_reference_scenario_bank,
)
from arena.experiments.q_learning_experiment import (
    create_q_learning_decision,
)
from arena.intelligence.checkpoint import load_q_learning_checkpoint
from arena.intelligence.dqn import DQNQNetwork, DQNStateEncoder
from arena.intelligence.dqn_checkpoint import load_dqn_checkpoint
from arena.intelligence.reinforcement_learning import (
    QLearning,
    RewardCalculator,
    StateEncoder,
)
from arena.resources.spawner import ResourceSpawner
from arena.simulation.engine import Simulation
from arena.simulation.world import WorldBounds


def _evaluate_comparison_episode(
    scenario,
    policy_type: str,
    genome,
    learner: QLearning | None,
    dqn_network: DQNQNetwork | None,
    episode_steps: int,
    fixed_delta_time: float,
) -> dict[str, Any]:
    """Evaluate one frozen policy on an independent scenario copy."""

    agents = [_copy_agent(agent, genome=genome) for agent in scenario.agents]
    resources = [_copy_resource(resource) for resource in scenario.resources]

    world = WorldBounds()
    episode_seed = (
        scenario.scenario_seed * 1_000_003
        + scenario.episode_index
        + 700_001
    )

    if policy_type == "random":
        decision_system = RandomPolicy(seed=episode_seed)
    else:
        decision_system = RuleBasedPolicy()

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
        decision_system=decision_system,
    )

    agent = agents[0]
    state_encoder = StateEncoder()
    dqn_encoder = DQNStateEncoder()
    reward_calculator = RewardCalculator()

    dqn_rng = np.random.default_rng(episode_seed)
    action_counts = {action.value: 0 for action in DecisionType}

    total_reward = 0.0
    initial_resources = agent.resources_collected
    initial_survival_time = agent.survival_time
    steps_completed = 0

    for _ in range(episode_steps):
        if not agent.alive:
            break

        perception = simulation.observe_agent(agent)

        if learner is not None:
            state = state_encoder.encode(perception)
            action = learner.select_greedy_action(state)
            decision = create_q_learning_decision(
                action,
                perception,
                boundary_threshold=state_encoder.boundary_danger_threshold,
            )

        elif dqn_network is not None:
            state = state_encoder.encode(perception)
            encoded_state = dqn_encoder.encode(state)
            q_values = dqn_network.forward(encoded_state)

            available_actions = QLearning.available_actions(state)
            available_indices = [
                DQNQNetwork.ACTION_ORDER.index(action)
                for action in available_actions
            ]

            best_value = max(q_values[index] for index in available_indices)
            best_actions = [
                DQNQNetwork.ACTION_ORDER[index]
                for index in available_indices
                if q_values[index] == best_value
            ]

            action = best_actions[
                int(dqn_rng.integers(0, len(best_actions)))
            ]

            decision = create_q_learning_decision(
                action,
                perception,
                boundary_threshold=state_encoder.boundary_danger_threshold,
            )

        else:
            decision = simulation.decide_agent(agent)

        action_counts[decision.action.value] += 1

        previous_resources = agent.resources_collected
        previous_survival_time = agent.survival_time
        was_alive = agent.alive

        simulation.action_executor.execute(agent, decision)
        simulation.update(fixed_delta_time)

        total_reward += reward_calculator.calculate(
            previous_resources=previous_resources,
            current_resources=agent.resources_collected,
            previous_survival_time=previous_survival_time,
            current_survival_time=agent.survival_time,
            was_alive=was_alive,
            is_alive=agent.alive,
        )

        steps_completed += 1

    return {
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


def evaluate_all_policies(
    imitation_checkpoint_path: str | Path,
    dqn_checkpoint_path: str | Path,
    q_learning_checkpoint_paths: dict[int, str | Path],
    scenario_seeds: tuple[int, ...] = DEFAULT_SCENARIO_SEEDS,
    episodes_per_seed: int = 10,
    resources_per_episode: int = 3,
    episode_steps: int = 600,
    fixed_delta_time: float = 1.0 / 60.0,
    run_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare five policy approaches using matched frozen evaluation."""

    imitation_path = Path(imitation_checkpoint_path)
    dqn_path = Path(dqn_checkpoint_path)

    for path, label in (
        (imitation_path, "Imitation"),
        (dqn_path, "DQN"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} checkpoint not found: {path}")

    if not q_learning_checkpoint_paths:
        raise ValueError("At least one Q-learning checkpoint is required.")

    # Load every checkpoint before running any simulations.
    imitation_genome = load_imitation_genome(imitation_path)
    dqn_loaded = load_dqn_checkpoint(dqn_path)
    dqn_network = dqn_loaded.network

    imitation_hash = _sha256_file(imitation_path)
    dqn_hash = _sha256_file(dqn_path)

    imitation_parameters_before = imitation_genome.parameters.copy()
    dqn_weights_before = [
        dqn_network.weights_input_hidden.copy(),
        dqn_network.bias_hidden.copy(),
        dqn_network.weights_hidden_output.copy(),
        dqn_network.bias_output.copy(),
    ]

    learners = {}
    q_hashes = {}
    q_metadata = {}
    q_integrity_before = {}

    for seed, path_value in sorted(q_learning_checkpoint_paths.items()):
        path = Path(path_value)

        if not path.exists():
            raise FileNotFoundError(f"Q-learning checkpoint not found: {path}")

        loaded = load_q_learning_checkpoint(path)
        learner = loaded.learner

        if learner.seed != seed:
            raise ValueError(
                f"Q-learning checkpoint seed mismatch: expected {seed}, "
                f"received {learner.seed}."
            )

        learners[seed] = learner
        q_hashes[seed] = _sha256_file(path)
        q_metadata[seed] = loaded.metadata
        q_integrity_before[seed] = (
            learner.q_table.get_entries(),
            learner.rng.getstate(),
        )

    scenarios = create_reference_scenario_bank(
        scenario_seeds=scenario_seeds,
        episodes_per_seed=episodes_per_seed,
        resources_per_episode=resources_per_episode,
    )

    definitions = {
        "rule_based": {
            "type": "rule_based",
            "genome": None,
            "learner": None,
            "dqn": None,
        },
        "random": {
            "type": "random",
            "genome": None,
            "learner": None,
            "dqn": None,
        },
        "imitation_seed_42": {
            "type": "imitation_learning",
            "genome": imitation_genome,
            "learner": None,
            "dqn": None,
        },
        "dqn_seed_42": {
            "type": "deep_q_learning",
            "genome": None,
            "learner": None,
            "dqn": dqn_network,
        },
    }

    for seed, learner in sorted(learners.items()):
        definitions[f"q_learning_seed_{seed}"] = {
            "type": "tabular_q_learning",
            "genome": None,
            "learner": learner,
            "dqn": None,
        }

    policy_results = {}

    for policy_id, definition in definitions.items():
        episodes = [
            _evaluate_comparison_episode(
                scenario=scenario,
                policy_type=definition["type"],
                genome=definition["genome"],
                learner=definition["learner"],
                dqn_network=definition["dqn"],
                episode_steps=episode_steps,
                fixed_delta_time=float(fixed_delta_time),
            )
            for scenario in scenarios
        ]

        policy_results[policy_id] = {
            "policy_type": definition["type"],
            "episodes": episodes,
            "summary": _summarize_episodes(episodes),
        }

    rule_results = {
        episode["scenario_id"]: episode["resources_collected"]
        for episode in policy_results["rule_based"]["episodes"]
    }

    for result in policy_results.values():
        differences = [
            episode["resources_collected"]
            - rule_results[episode["scenario_id"]]
            for episode in result["episodes"]
        ]

        result["summary"]["mean_paired_resource_difference_vs_rule_based"] = (
            fmean(differences)
        )
        result["summary"]["sample_std_paired_resource_difference_vs_rule_based"] = (
            stdev(differences) if len(differences) > 1 else 0.0
        )

    # Verify that evaluation did not alter any learned parameters or files.
    imitation_unchanged = np.array_equal(
        imitation_genome.parameters,
        imitation_parameters_before,
    )
    dqn_unchanged = all(
        np.array_equal(current, original)
        for current, original in zip(
            (
                dqn_network.weights_input_hidden,
                dqn_network.bias_hidden,
                dqn_network.weights_hidden_output,
                dqn_network.bias_output,
            ),
            dqn_weights_before,
        )
    )

    q_integrity = {}
    for seed, learner in learners.items():
        original_table, original_rng = q_integrity_before[seed]
        path = Path(q_learning_checkpoint_paths[seed])

        q_integrity[str(seed)] = {
            "q_table_unchanged": learner.q_table.get_entries() == original_table,
            "rng_unchanged": learner.rng.getstate() == original_rng,
            "checkpoint_file_unchanged": _sha256_file(path) == q_hashes[seed],
        }

    integrity = {
        "imitation_parameters_unchanged": imitation_unchanged,
        "imitation_checkpoint_unchanged": (
            _sha256_file(imitation_path) == imitation_hash
        ),
        "dqn_parameters_unchanged": dqn_unchanged,
        "dqn_checkpoint_unchanged": _sha256_file(dqn_path) == dqn_hash,
        "q_learning": q_integrity,
    }

    if not all(
        integrity[key]
        for key in (
            "imitation_parameters_unchanged",
            "imitation_checkpoint_unchanged",
            "dqn_parameters_unchanged",
            "dqn_checkpoint_unchanged",
        )
    ):
        raise RuntimeError("A learned policy changed during evaluation.")

    if any(not all(checks.values()) for checks in q_integrity.values()):
        raise RuntimeError("Q-learning integrity check failed.")

    checkpoint_manifest = {
        "imitation_seed_42": {
            "path": str(imitation_path),
            "sha256": imitation_hash,
        },
        "dqn_seed_42": {
            "path": str(dqn_path),
            "sha256": dqn_hash,
            "metadata": dqn_loaded.metadata,
        },
        **{
            f"q_learning_seed_{seed}": {
                "path": str(q_learning_checkpoint_paths[seed]),
                "sha256": q_hashes[seed],
                "training_seed": seed,
                "metadata": q_metadata[seed],
            }
            for seed in sorted(learners)
        },
    }

    return {
        "experiment": "M88 - Matched Frozen Policy Comparison",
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
            "learning_during_evaluation": False,
            "exploration_during_evaluation": False,
                        "dqn_action_selection": (
                "greedy over available actions; seeded tie-breaking"
            ),
            "random_action_selection": (
                "uniform over available actions; seeded per scenario"
            ),
            "dqn_training_environment": "two agents per episode",
            "evaluation_environment_difference": (
                "DQN was trained with two agents but evaluated here in the "
                "established one-agent R1 reference scenarios."
            ),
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
        "run_provenance": run_provenance or {},
        "policies": policy_results,
    }
