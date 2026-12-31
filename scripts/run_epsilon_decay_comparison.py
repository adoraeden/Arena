"""Compare Q-learning exploration-decay schedules under matched evaluation.

This experiment leaves the Q-learning algorithm unchanged. It trains the same
five seeds with three epsilon decay rates, then evaluates each schedule's
checkpoints on the same frozen reference scenarios.
"""
import json
import subprocess
from pathlib import Path
from platform import python_version
from statistics import fmean

import numpy as np

from arena.experiments.matched_policy_evaluation import (
    DEFAULT_SCENARIO_SEEDS,
    evaluate_matched_policies,
)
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

SEEDS = (42, 123, 7, 99, 2026)
DECAY_RATES = (0.99, 0.97, 0.95)

TRAINING_CONFIGURATION = {
    "episode_count": 100,
    "agents_per_episode": 1,
    "resources_per_episode": 3,
    "episode_steps": 600,
    "fixed_delta_time": 1.0 / 60.0,
}

EPSILON_CONFIGURATION = {
    "initial_epsilon": 1.0,
    "minimum_epsilon": 0.05,
}

EVALUATION_CONFIGURATION = {
    "scenario_seeds": DEFAULT_SCENARIO_SEEDS,
    "episodes_per_seed": 10,
    "resources_per_episode": 3,
    "episode_steps": 600,
    "fixed_delta_time": 1.0 / 60.0,
}

IMITATION_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "imitation_policy_xavier_seed_42.npz"
)
CHECKPOINTS_DIR = (
    PROJECT_ROOT / "checkpoints" / "q_learning" / "r2_epsilon_decay"
)
RESULTS_DIR = (
    PROJECT_ROOT / "results" / "policy_evaluation" / "r2_epsilon_decay"
)


def rate_label(decay_rate: float) -> str:
    """Return a filesystem-safe label for one decay rate."""
    return f"{decay_rate:.2f}".replace(".", "_")


def read_git_value(*arguments: str) -> str | None:
    """Read Git provenance without changing the repository."""
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return result.stdout.strip()


def collect_run_provenance() -> dict:
    """Record the source revision and runtime used for this experiment."""
    status = read_git_value("status", "--porcelain")
    return {
        "git_commit": read_git_value("rev-parse", "HEAD"),
        "working_tree_dirty": None if status is None else bool(status),
        "python_version": python_version(),
        "numpy_version": np.__version__,
    }


def serialize_episode(episode: QLearningTrainingEpisode) -> dict:
    """Convert one training episode into JSON-compatible metrics."""
    result = episode.result
    return {
        "episode_number": episode.episode_number,
        "epsilon": episode.epsilon,
        "steps_completed": result.steps_completed,
        "total_reward": result.total_reward,
        "resources_collected": result.resources_collected,
        "survival_time": result.survival_time,
        "final_energy": result.final_energy,
        "agent_survived": result.agent_survived,
        "terminated": result.terminated,
    }


def summarize_training(episodes: list[dict]) -> dict:
    """Calculate descriptive training metrics."""
    return {
        "mean_resources_collected": fmean(
            item["resources_collected"] for item in episodes
        ),
        "mean_total_reward": fmean(
            item["total_reward"] for item in episodes
        ),
        "mean_survival_time": fmean(
            item["survival_time"] for item in episodes
        ),
        "survival_rate": fmean(
            float(item["agent_survived"]) for item in episodes
        ),
        "final_episode_epsilon": episodes[-1]["epsilon"],
        "epsilon_after_final_decay": max(
            EPSILON_CONFIGURATION["minimum_epsilon"],
            EPSILON_CONFIGURATION["initial_epsilon"]
            * (episodes[-1]["epsilon"] / EPSILON_CONFIGURATION["initial_epsilon"])
            * 1.0,
        ),
    }


def save_json(report: dict, path: Path) -> None:
    """Save a complete JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=4, allow_nan=False)


def train_schedule(decay_rate: float) -> tuple[dict, dict[int, Path]]:
    """Train five independent checkpoints with one epsilon decay rate."""
    label = rate_label(decay_rate)
    schedule_checkpoints = {}
    seed_reports = []

    for seed in SEEDS:
        print("\n" + "=" * 68)
        print(f"TRAINING — DECAY RATE {decay_rate:.2f} — SEED {seed}")
        print("=" * 68)

        learner = QLearning(seed=seed)
        scheduler = EpsilonScheduler(
            **EPSILON_CONFIGURATION,
            decay_rate=decay_rate,
        )
        training = train_q_learning(
            learner=learner,
            seed=seed,
            epsilon_scheduler=scheduler,
            **TRAINING_CONFIGURATION,
        )

        checkpoint_path = (
            CHECKPOINTS_DIR
            / f"r2_epsilon_decay_{label}_seed_{seed}.json"
        )
        save_q_learning_checkpoint(
            learner=learner,
            path=checkpoint_path,
            metadata={
                "experiment": "R2 - Epsilon Decay Schedule Comparison",
                "training_seed": seed,
                "decay_rate": decay_rate,
                "epsilon_configuration": {
                    **EPSILON_CONFIGURATION,
                    "decay_rate": decay_rate,
                },
                "training_configuration": TRAINING_CONFIGURATION,
            },
        )
        schedule_checkpoints[seed] = checkpoint_path

        episode_records = [serialize_episode(item) for item in training]
        seed_report = {
            "seed": seed,
            "decay_rate": decay_rate,
            "episodes_completed": len(episode_records),
            "final_epsilon_after_decay": scheduler.current_epsilon,
            "summary": summarize_training(episode_records),
            "checkpoint_path": str(checkpoint_path),
            "episodes": episode_records,
        }
        seed_reports.append(seed_report)

        print(f"Episodes: {len(episode_records)}")
        print(f"Final epsilon: {scheduler.current_epsilon:.4f}")
        print(
            "Mean resources collected: "
            f"{seed_report['summary']['mean_resources_collected']:.4f}"
        )
        print(f"Checkpoint: {checkpoint_path}")

    report = {
        "experiment": "R2 - Epsilon Decay Schedule Comparison",
        "decay_rate": decay_rate,
        "seeds": list(SEEDS),
        "training_configuration": TRAINING_CONFIGURATION,
        "epsilon_configuration": {
            **EPSILON_CONFIGURATION,
            "decay_rate": decay_rate,
        },
        "runs": seed_reports,
    }
    save_json(report, RESULTS_DIR / f"training_{label}.json")
    return report, schedule_checkpoints


def evaluate_schedule(
    decay_rate: float,
    checkpoints: dict[int, Path],
    provenance: dict,
) -> dict:
    """Evaluate one schedule's frozen policies on the shared R1 scenario bank."""
    label = rate_label(decay_rate)
    report = evaluate_matched_policies(
        imitation_checkpoint_path=IMITATION_CHECKPOINT,
        q_learning_checkpoint_paths=checkpoints,
        run_provenance={
            **provenance,
            "experiment": "R2 - Epsilon Decay Schedule Comparison",
            "epsilon_decay_rate": decay_rate,
        },
        **EVALUATION_CONFIGURATION,
    )
    report["experiment"] = "R2 - Epsilon Decay Schedule Comparison"
    report["epsilon_decay_rate"] = decay_rate
    report["training_seeds"] = list(SEEDS)
    report["training_configuration"] = TRAINING_CONFIGURATION
    report["epsilon_configuration"] = {
        **EPSILON_CONFIGURATION,
        "decay_rate": decay_rate,
    }
    save_json(report, RESULTS_DIR / f"evaluation_{label}.json")

    print("\n" + "-" * 68)
    print(f"FROZEN EVALUATION — DECAY RATE {decay_rate:.2f}")
    print("-" * 68)
    for policy_id, result in report["policies"].items():
        summary = result["summary"]
        print(
            f"{policy_id:32} "
            f"{summary['mean_resources_collected']:.4f} "
            f"+/- {summary['sample_std_resources_collected']:.4f}"
        )
    print(f"Integrity checks: {report['integrity']}")
    return report


def main() -> None:
    """Run all training schedules, then matched frozen evaluations."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    provenance = collect_run_provenance()

    print("=" * 68)
    print("ARENA — R2 EPSILON DECAY SCHEDULE COMPARISON")
    print("=" * 68)
    print(f"Git commit: {provenance['git_commit']}")
    print(f"Decay rates: {DECAY_RATES}")
    print(f"Training seeds: {SEEDS}")
    print("Training runs: 15 (3 schedules × 5 seeds)")
    print("Evaluation: 50 shared frozen scenarios per schedule")
    print("Original M87 checkpoints are not overwritten.")

    trained = {}
    for decay_rate in DECAY_RATES:
        training_report, checkpoints = train_schedule(decay_rate)
        trained[decay_rate] = {
            "training": training_report,
            "checkpoints": checkpoints,
        }

    evaluations = {}
    for decay_rate in DECAY_RATES:
        evaluations[decay_rate] = evaluate_schedule(
            decay_rate=decay_rate,
            checkpoints=trained[decay_rate]["checkpoints"],
            provenance=provenance,
        )

    aggregate = {
        "experiment": "R2 - Epsilon Decay Schedule Comparison",
        "decay_rates": list(DECAY_RATES),
        "training_seeds": list(SEEDS),
        "training_configuration": TRAINING_CONFIGURATION,
        "evaluation_configuration": {
            **EVALUATION_CONFIGURATION,
            "scenario_count": (
                len(EVALUATION_CONFIGURATION["scenario_seeds"])
                * EVALUATION_CONFIGURATION["episodes_per_seed"]
            ),
        },
        "provenance": provenance,
        "schedule_results": {
            rate_label(rate): {
                "training": trained[rate]["training"],
                "evaluation": evaluations[rate],
            }
            for rate in DECAY_RATES
        },
    }
    save_json(aggregate, RESULTS_DIR / "r2_epsilon_decay_comparison.json")

    print("\n" + "=" * 68)
    print("R2 EPSILON DECAY COMPARISON COMPLETE")
    print("=" * 68)
    print(f"Full report: {RESULTS_DIR / 'r2_epsilon_decay_comparison.json'}")
    print("Review per-seed and per-scenario results before drawing conclusions.")


if __name__ == "__main__":
    main()
