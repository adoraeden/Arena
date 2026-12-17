
import json
from pathlib import Path

from arena.experiments.imitation_policy_evaluation import (
    evaluate_imitation_policy,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "imitation_policy_xavier_seed_42.npz"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "imitation_policy_evaluation"

SEEDS = (42, 123, 7, 99, 2026)

CONFIGURATION = {
    "episode_count": 10,
    "agents_per_episode": 5,
    "resources_per_episode": 3,
    "episode_duration": 10.0,
    "fixed_delta_time": 1.0 / 60.0,
}


def print_summary(name: str, summary: dict) -> None:
    """Print average simulation performance."""
    print(f"\n{name}")
    print(f"Average survivors: {summary['average_survivors']:.2f}")
    print(f"Survival rate: {summary['average_survival_rate']:.2%}")
    print(
        f"Resources per agent: "
        f"{summary['average_resources_per_agent']:.2f}"
    )
    print(
        f"Average survival time: "
        f"{summary['average_survival_time']:.2f} seconds"
    )
    print(f"Average final energy: {summary['average_final_energy']:.2f}")
    print(f"Average fitness: {summary['average_fitness']:.2f}")


def main() -> None:
    """Evaluate both policies across multiple random seeds."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for seed in SEEDS:
        print("\n" + "=" * 55)
        print(f"RUNNING M83 EVALUATION — SEED {seed}")
        print("=" * 55)

        report = evaluate_imitation_policy(
            checkpoint_path=CHECKPOINT_PATH,
            seed=seed,
            **CONFIGURATION,
        )

        report_path = (
            RESULTS_DIR
            / f"m83_imitation_policy_evaluation_seed_{seed}.json"
        )

        with report_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

        rule_summary = report["rule_based"]["summary"]
        neural_summary = report["imitation_neural"]["summary"]

        print_summary("RULE-BASED POLICY", rule_summary)
        print_summary("XAVIER IMITATION POLICY", neural_summary)

        all_results.append({
            "seed": seed,
            "rule_based": rule_summary,
            "imitation_neural": neural_summary,
        })

        print(f"\nSeed report saved: {report_path}")

    aggregate_report = {
        "experiment": "M83 - Multi-Seed Imitation Policy Evaluation",
        "seeds": list(SEEDS),
        "episodes_per_policy": CONFIGURATION["episode_count"] * len(SEEDS),
        "results": all_results,
    }

    aggregate_path = RESULTS_DIR / "m83_multi_seed_summary.json"

    with aggregate_path.open("w", encoding="utf-8") as file:
        json.dump(aggregate_report, file, indent=4)

    print("\n" + "=" * 55)
    print("MULTI-SEED EVALUATION COMPLETE")
    print(f"Seeds tested: {SEEDS}")
    print(f"Total episodes per policy: {len(SEEDS) * 10}")
    print(f"Aggregate report: {aggregate_path}")


if __name__ == "__main__":
    main()
