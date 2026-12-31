
import json
from pathlib import Path
from statistics import fmean

from arena.experiments.q_learning_experiment import (
    QLearningTrainingEpisode,
    train_q_learning,
)
from arena.intelligence.checkpoint import save_q_learning_checkpoint
from arena.intelligence.reinforcement_learning import (
    EpsilonScheduler,
    QLearning,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results" / "q_learning_training"

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints" / "q_learning"

CHECKPOINT_RUN_DIR = RESULTS_DIR / "m87_checkpoint_run"

SEEDS = (42, 123, 7, 99, 2026)

CONFIGURATION = {
    "episode_count": 100,
    "agents_per_episode": 1,
    "resources_per_episode": 3,
    "episode_steps": 600,
    "fixed_delta_time": 1.0 / 60.0,
}

EPSILON_CONFIGURATION = {
    "initial_epsilon": 1.0,
    "minimum_epsilon": 0.05,
    "decay_rate": 0.99,
}


def serialize_episode(
    training_episode: QLearningTrainingEpisode,
) -> dict:
    """Convert one training episode into JSON-compatible data."""
    result = training_episode.result

    return {
        "episode_number": training_episode.episode_number,
        "epsilon": training_episode.epsilon,
        "steps_completed": result.steps_completed,
        "total_reward": result.total_reward,
        "resources_collected": result.resources_collected,
        "survival_time": result.survival_time,
        "final_energy": result.final_energy,
        "agent_survived": result.agent_survived,
        "terminated": result.terminated,
    }


def summarize_episodes(episodes: list[dict]) -> dict:
    """Calculate descriptive averages across training episodes."""
    return {
        "mean_total_reward": fmean(
            episode["total_reward"] for episode in episodes
        ),
        "mean_resources_collected": fmean(
            episode["resources_collected"] for episode in episodes
        ),
        "mean_survival_time": fmean(
            episode["survival_time"] for episode in episodes
        ),
        "mean_final_energy": fmean(
            episode["final_energy"] for episode in episodes
        ),
        "mean_steps_completed": fmean(
            episode["steps_completed"] for episode in episodes
        ),
        "survival_rate": fmean(
            float(episode["agent_survived"])
            for episode in episodes
        ),
        "termination_rate": fmean(
            float(episode["terminated"])
            for episode in episodes
        ),
    }


def run_training_seed(seed: int) -> dict:
    """Train and checkpoint an independent Q-learning agent."""
    learner = QLearning(seed=seed)

    scheduler = EpsilonScheduler(
        **EPSILON_CONFIGURATION
    )

    training_episodes = train_q_learning(
        learner=learner,
        seed=seed,
        epsilon_scheduler=scheduler,
        **CONFIGURATION,
    )

    # Save the Q-table learned during this training run.
    checkpoint_path = (
        CHECKPOINTS_DIR / f"m87_q_learning_seed_{seed}.json"
    )

    save_q_learning_checkpoint(
        learner=learner,
        path=checkpoint_path,
        metadata={
            "experiment": "M87 - Q-learning checkpoint persistence",
            "training_seed": seed,
            "episodes_completed": len(training_episodes),
            "configuration": CONFIGURATION,
            "epsilon_configuration": EPSILON_CONFIGURATION,
        },
    )

    print(f"Q-learning checkpoint saved: {checkpoint_path}")

    episode_records = [
        serialize_episode(episode)
        for episode in training_episodes
    ]

    return {
        "seed": seed,
        "configuration": CONFIGURATION,
        "epsilon_configuration": EPSILON_CONFIGURATION,
        "episodes_completed": len(episode_records),
        "final_epsilon": scheduler.current_epsilon,
        "summary": summarize_episodes(episode_records),
        "episodes": episode_records,
    }


def save_json(report: dict, path: Path) -> None:
    """Save a research report as formatted JSON."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)


def main() -> None:
    """Run multi-seed Q-learning training with checkpoint persistence."""
    CHECKPOINT_RUN_DIR.mkdir(parents=True, exist_ok=True)

    all_runs = []

    for seed in SEEDS:
        print("\n" + "=" * 55)
        print(f"RUNNING M87 Q-LEARNING TRAINING — SEED {seed}")
        print("=" * 55)

        report = run_training_seed(seed)

        report_path = (
            CHECKPOINT_RUN_DIR
            / f"m87_q_learning_training_seed_{seed}.json"
        )

        save_json(report, report_path)

        summary = report["summary"]

        print(f"Episodes completed: {report['episodes_completed']}")
        print(f"Final epsilon: {report['final_epsilon']:.4f}")
        print(
            f"Mean reward: "
            f"{summary['mean_total_reward']:.4f}"
        )
        print(
            f"Mean resources collected: "
            f"{summary['mean_resources_collected']:.4f}"
        )
        print(
            f"Mean survival time: "
            f"{summary['mean_survival_time']:.2f} seconds"
        )
        print(
            f"Survival rate: "
            f"{summary['survival_rate']:.2%}"
        )
        print(f"Seed report saved: {report_path}")

        all_runs.append(report)

    aggregate_report = {
        "experiment": (
            "M87 - Multi-Seed Tabular Q-Learning "
            "Training with Checkpoint Persistence"
        ),
        "seeds": list(SEEDS),
        "seed_count": len(SEEDS),
        "total_training_episodes": (
            len(SEEDS) * CONFIGURATION["episode_count"]
        ),
        "configuration": CONFIGURATION,
        "epsilon_configuration": EPSILON_CONFIGURATION,
        "runs": all_runs,
    }

    aggregate_path = (
        CHECKPOINT_RUN_DIR / "m87_q_learning_training_summary.json"
    )

    save_json(aggregate_report, aggregate_path)

    print("\n" + "=" * 55)
    print("M87 Q-LEARNING TRAINING COMPLETE")
    print("=" * 55)
    print(f"Seeds tested: {SEEDS}")
    print(
        f"Total training episodes: "
        f"{aggregate_report['total_training_episodes']}"
    )
    print(f"Aggregate report: {aggregate_path}")


if __name__ == "__main__":
    main()
