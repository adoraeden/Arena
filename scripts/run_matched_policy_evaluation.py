import json
import subprocess
import sys
from pathlib import Path
from platform import platform as platform_description
from platform import python_version

import numpy as np

from arena.experiments.matched_policy_evaluation import (
    DEFAULT_Q_LEARNING_SEEDS,
    DEFAULT_SCENARIO_SEEDS,
    evaluate_matched_policies,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMITATION_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "imitation_policy_xavier_seed_42.npz"
)

Q_LEARNING_CHECKPOINTS = {
    seed: (
        PROJECT_ROOT
        / "checkpoints"
        / "q_learning"
        / f"m87_q_learning_seed_{seed}.json"
    )
    for seed in DEFAULT_Q_LEARNING_SEEDS
}

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "policy_evaluation"
    / "r1_matched_reference"
)

CONFIGURATION = {
    "scenario_seeds": DEFAULT_SCENARIO_SEEDS,
    "episodes_per_seed": 10,
    "resources_per_episode": 3,
    "episode_steps": 600,
    "fixed_delta_time": 1.0 / 60.0,
}


def read_git_value(*arguments: str) -> str | None:
    """Read one piece of Git provenance without changing the repository."""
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


def read_dependency_versions() -> list[dict[str, str]]:
    """Return installed package names and versions for run provenance."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "list", "--format=json"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "Unable to record the installed dependency environment."
        ) from error

    packages = json.loads(result.stdout)
    return [
        {"name": package["name"], "version": package["version"]}
        for package in sorted(
            packages,
            key=lambda package: package["name"].casefold(),
        )
    ]


def collect_run_provenance() -> dict:
    """Record the code revision and local runtime used for this evaluation."""
    working_tree_status = read_git_value("status", "--porcelain")

    return {
        "git_commit": read_git_value("rev-parse", "HEAD"),
        "working_tree_dirty": (
            None
            if working_tree_status is None
            else bool(working_tree_status)
        ),
        "python_version": python_version(),
        "platform": platform_description(),
        "numpy_version": np.__version__,
        "dependency_versions": read_dependency_versions(),
    }


def save_report(report: dict, path: Path) -> None:
    """Write the complete episode-level and aggregate report as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=4, allow_nan=False)


def main() -> None:
    """Run the R1 matched frozen-policy reference evaluation."""
    provenance = collect_run_provenance()

    print("=" * 68)
    print("ARENA — R1 MATCHED FROZEN POLICY EVALUATION")
    print("=" * 68)
    print(f"Git commit: {provenance['git_commit']}")
    print(f"Working tree dirty: {provenance['working_tree_dirty']}")
    print(f"Scenario seeds: {CONFIGURATION['scenario_seeds']}")
    print("Episodes per seed: 10")
    print("Total matched scenarios: 50")
    print("Policies: rule-based, Xavier imitation, five Q-learning checkpoints")

    report = evaluate_matched_policies(
        imitation_checkpoint_path=IMITATION_CHECKPOINT,
        q_learning_checkpoint_paths=Q_LEARNING_CHECKPOINTS,
        run_provenance=provenance,
        **CONFIGURATION,
    )

    save_report(
        report,
        RESULTS_DIR / "r1_matched_policy_evaluation.json",
    )

    print("\nRESULTS — MEAN RESOURCES COLLECTED PER EPISODE")
    print("-" * 68)

    for policy_id, result in report["policies"].items():
        summary = result["summary"]
        print(
            f"{policy_id:32} "
            f"{summary['mean_resources_collected']:.4f} "
            f"+/- {summary['sample_std_resources_collected']:.4f}"
        )
        print(
            " " * 4
            + "paired difference vs rule-based: "
            f"{summary['mean_paired_resource_difference_vs_rule_based']:.4f}"
        )

    print("\nCHECKPOINT SHA-256")
    print("-" * 68)

    for policy_id, checkpoint in report["checkpoint_manifest"].items():
        print(f"{policy_id}: {checkpoint['sha256']}")

    print("\nINTEGRITY")
    print("-" * 68)
    print(
        "Imitation parameters unchanged: "
        f"{report['integrity']['imitation_parameters_unchanged']}"
    )
    print(
        "Imitation checkpoint unchanged: "
        f"{report['integrity']['imitation_checkpoint_file_unchanged']}"
    )

    for seed, checks in report["integrity"]["q_learning"].items():
        print(f"Q-learning seed {seed}: {checks}")

    print(f"\nFull report: {RESULTS_DIR / 'r1_matched_policy_evaluation.json'}")
    print(
        "Evaluation completed. Review raw episode records before interpreting results."
    )


if __name__ == "__main__":
    main()
