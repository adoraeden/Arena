
import json
from pathlib import Path

from arena.experiments.q_learning_policy_evaluation import (
    evaluate_q_learning_policy,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints" / "q_learning"

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "q_learning_policy_evaluation"
    / "m87_frozen_evaluation"
)

SEEDS = (42, 123, 7, 99, 2026)

# All five checkpoints receive exactly the same evaluation scenarios.
EVALUATION_SEED = 2027

CONFIGURATION = {
    "episode_count": 10,
    "agents_per_episode": 1,
    "resources_per_episode": 3,
    "episode_steps": 600,
    "fixed_delta_time": 1.0 / 60.0,
}


def save_json(report: dict, path: Path) -> None:
    """Save a formatted JSON research report."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)


def print_summary(training_seed: int, summary: dict) -> None:
    """Print the evaluation results for one trained checkpoint."""
    print(f"\nTRAINING SEED: {training_seed}")
    print(
        f"Mean resources collected: "
        f"{summary['mean_resources_collected']:.4f}"
    )
    print(
        f"Mean total reward: "
        f"{summary['mean_total_reward']:.4f}"
    )
    print(
        f"Mean survival time: "
        f"{summary['mean_survival_time']:.2f} seconds"
    )
    print(f"Survival rate: {summary['survival_rate']:.2%}")
    print(
        f"Mean unseen states encountered: "
        f"{summary['mean_unseen_states_encountered']:.2f}"
    )


def main() -> None:
    """Evaluate all five trained Q-learning checkpoints."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for seed in SEEDS:
        print("\n" + "=" * 60)
        print(f"M87 FROZEN Q-LEARNING EVALUATION — SEED {seed}")
        print("=" * 60)

        checkpoint_path = (
            CHECKPOINTS_DIR / f"m87_q_learning_seed_{seed}.json"
        )

        report = evaluate_q_learning_policy(
            checkpoint_path=checkpoint_path,
            seed=EVALUATION_SEED,
            **CONFIGURATION,
        )

        if report["training_seed"] != seed:
            raise ValueError(
                f"Checkpoint seed mismatch: expected {seed}, "
                f"received {report['training_seed']}."
            )

        report_path = (
            RESULTS_DIR
            / f"m87_frozen_evaluation_seed_{seed}.json"
        )

        save_json(report, report_path)

        print_summary(seed, report["summary"])

        print(
            "Q-table unchanged: "
            f"{report['integrity']['q_table_unchanged']}"
        )
        print(
            "Learner RNG unchanged: "
            f"{report['integrity']['learner_rng_unchanged']}"
        )
        print(f"Report saved: {report_path}")

        if not all(report["integrity"].values()):
            raise RuntimeError(
                f"Frozen evaluation integrity check failed for seed {seed}."
            )

        all_results.append({
            "training_seed": seed,
            "checkpoint": str(checkpoint_path),
            "summary": report["summary"],
            "integrity": report["integrity"],
        })

    aggregate_report = {
        "experiment": "M87 - Multi-Seed Frozen Q-Learning Evaluation",
        "training_seeds": list(SEEDS),
        "evaluation_seed": EVALUATION_SEED,
        "checkpoint_count": len(SEEDS),
        "episodes_per_checkpoint": CONFIGURATION["episode_count"],
        "total_evaluation_episodes": (
            len(SEEDS) * CONFIGURATION["episode_count"]
        ),
        "configuration": CONFIGURATION,
        "policy": {
            "action_selection": "greedy",
            "learning_during_evaluation": False,
            "exploration_during_evaluation": False,
        },
        "results": all_results,
    }

    aggregate_path = RESULTS_DIR / "m87_frozen_evaluation_summary.json"
    save_json(aggregate_report, aggregate_path)

    print("\n" + "=" * 60)
    print("M87 FROZEN EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Training seeds: {SEEDS}")
    print(f"Total evaluation episodes: {len(SEEDS) * 10}")
    print(f"Evaluation seed: {EVALUATION_SEED}")
    print(f"Aggregate report: {aggregate_path}")


if __name__ == "__main__":
    main()
