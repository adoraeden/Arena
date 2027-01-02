
"""Run and save a reproducible DQN training experiment."""

import json
from pathlib import Path

from arena.experiments.dqn_experiment import train_dqn
from arena.intelligence.dqn import DQNQNetwork, DQNTrainer
from arena.intelligence.dqn_checkpoint import save_dqn_checkpoint

SEED = 42

CONFIG = {
    "episode_count": 100,
    "agents_per_episode": 2,
    "resources_per_episode": 3,
    "episode_steps": 600,
    "batch_size": 32,
    "replay_capacity": 10_000,
    "seed": SEED,
}


def main() -> None:
    network = DQNQNetwork(seed=SEED)

    trainer = DQNTrainer(
        network=network,
        learning_rate=0.01,
        discount_factor=0.99,
        target_sync_interval=100,
    )

    print("Starting DQN training...")
    print(f"Configuration: {CONFIG}")

    results = train_dqn(
        trainer=trainer,
        **CONFIG,
    )

    output_dir = Path("results/dqn_training")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_file = output_dir / "dqn_seed_42.npz"
    report_file = output_dir / "dqn_seed_42.json"

    metadata = {
        "experiment": "DQN simulation training",
        "seed": SEED,
        "configuration": CONFIG,
        "learning_rate": trainer.learning_rate,
        "discount_factor": trainer.discount_factor,
        "target_sync_interval": trainer.target_sync_interval,
        "training_steps": trainer.training_steps,
    }

    save_dqn_checkpoint(
        network=network,
        path=checkpoint_file,
        metadata=metadata,
    )

    report = {
        **metadata,
        "checkpoint": str(checkpoint_file),
        "replay_buffer_size": len(results.replay_buffer),
        "episodes": [
            {
                "episode_number": episode.episode_number,
                "epsilon": episode.epsilon,
                "steps_completed": episode.result.steps_completed,
                "total_reward": episode.result.total_reward,
                "resources_collected": (
                    episode.result.resources_collected
                ),
                "survival_time": episode.result.survival_time,
                "final_energy": episode.result.final_energy,
                "agent_survived": episode.result.agent_survived,
                "terminated": episode.result.terminated,
                "average_loss": episode.result.average_loss,
                "training_updates": episode.result.training_updates,
            }
            for episode in results.episodes
        ],
    }

    report_file.write_text(
        json.dumps(report, indent=4, allow_nan=False),
        encoding="utf-8",
    )

    print("\nDQN training completed.")
    print(f"Training updates: {trainer.training_steps}")
    print(f"Checkpoint saved: {checkpoint_file}")
    print(f"Training report saved: {report_file}")


if __name__ == "__main__":
    main()
