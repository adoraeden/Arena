
"""Evaluate a saved DQN policy without further training."""

import json
from pathlib import Path

from arena.experiments.dqn_experiment import evaluate_dqn
from arena.intelligence.dqn_checkpoint import load_dqn_checkpoint

CHECKPOINT = Path("results/dqn_training/dqn_seed_42.npz")
OUTPUT_DIR = Path("results/dqn_evaluation")

EVALUATION_SEEDS = [10_000, 20_000, 30_000, 40_000, 50_000]

CONFIG = {
    "episode_count": 20,
    "agents_per_episode": 2,
    "resources_per_episode": 3,
    "episode_steps": 600,
}


def main() -> None:
    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"DQN checkpoint not found: {CHECKPOINT}. "
            "Run scripts/run_dqn_training.py first."
        )

    loaded = load_dqn_checkpoint(CHECKPOINT)
    network = loaded.network

    print("Loaded trained DQN checkpoint.")
    print(f"Training metadata: {loaded.metadata}")
    print(f"Evaluation configuration: {CONFIG}")

    episodes = []

    for seed in EVALUATION_SEEDS:
        print(f"\nEvaluating seed {seed}...")

        results = evaluate_dqn(
            network=network,
            seed=seed,
            **CONFIG,
        )

        for episode in results.episodes:
            result = episode.result

            episodes.append({
                "seed": seed,
                "episode_number": episode.episode_number,
                "steps_completed": result.steps_completed,
                "total_reward": result.total_reward,
                "resources_collected": result.resources_collected,
                "survival_time": result.survival_time,
                "final_energy": result.final_energy,
                "agent_survived": result.agent_survived,
                "terminated": result.terminated,
                "average_loss": result.average_loss,
                "training_updates": result.training_updates,
            })

    count = len(episodes)

    summary = {
        "episode_count": count,
        "mean_reward": (
            sum(item["total_reward"] for item in episodes) / count
        ),
        "mean_resources_collected": (
            sum(item["resources_collected"] for item in episodes) / count
        ),
        "mean_survival_time": (
            sum(item["survival_time"] for item in episodes) / count
        ),
        "survival_rate": (
            sum(item["agent_survived"] for item in episodes) / count
        ),
        "mean_final_energy": (
            sum(item["final_energy"] for item in episodes) / count
        ),
        "total_training_updates_during_evaluation": sum(
            item["training_updates"] for item in episodes
        ),
    }

    report = {
        "experiment": "DQN held-out policy evaluation",
        "checkpoint": str(CHECKPOINT),
        "training_metadata": loaded.metadata,
        "evaluation_configuration": CONFIG,
        "evaluation_seeds": EVALUATION_SEEDS,
        "exploration_epsilon": 0.0,
        "summary": summary,
        "episodes": episodes,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "dqn_evaluation.json"

    output_file.write_text(
        json.dumps(report, indent=4, allow_nan=False),
        encoding="utf-8",
    )

    print("\n========== DQN EVALUATION SUMMARY ==========")
    print(f"Episodes: {summary['episode_count']}")
    print(f"Mean reward: {summary['mean_reward']:.4f}")
    print(
        "Mean resources collected: "
        f"{summary['mean_resources_collected']:.4f}"
    )
    print(
        f"Mean survival time: {summary['mean_survival_time']:.4f}"
    )
    print(f"Survival rate: {summary['survival_rate']:.2%}")
    print(f"Mean final energy: {summary['mean_final_energy']:.4f}")
    print(
        "Training updates during evaluation: "
        f"{summary['total_training_updates_during_evaluation']}"
    )
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
