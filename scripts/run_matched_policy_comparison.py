
from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from arena.experiments.matched_policy_comparison import (
    DEFAULT_SCENARIO_SEEDS,
    evaluate_all_policies,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMITATION_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "imitation_policy_xavier_seed_42.npz"
)
DQN_CHECKPOINT = (
    PROJECT_ROOT / "results" / "dqn_training" / "dqn_seed_42.npz"
)

Q_LEARNING_SEEDS = (42, 123, 7, 99, 2026)
Q_LEARNING_CHECKPOINTS = {
    seed: (
        PROJECT_ROOT
        / "checkpoints"
        / "q_learning"
        / f"m87_q_learning_seed_{seed}.json"
    )
    for seed in Q_LEARNING_SEEDS
}

OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "policy_evaluation"
    / "m88_matched_comparison"
    / "m88_matched_policy_comparison.json"
)

EPISODES_PER_SEED = 10
RESOURCES_PER_EPISODE = 3
EPISODE_STEPS = 600
FIXED_DELTA_TIME = 1.0 / 60.0


def _git_output(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return result.stdout.strip()


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def collect_run_provenance() -> dict[str, Any]:
    return {
        "git_commit": _git_output("rev-parse", "HEAD"),
        "git_branch": _git_output("branch", "--show-current"),
        "git_status": _git_output("status", "--short"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": _package_version("numpy"),
        "pytest_version": _package_version("pytest"),
        "ruff_version": _package_version("ruff"),
    }


def main() -> None:
    required_paths = [
        IMITATION_CHECKPOINT,
        DQN_CHECKPOINT,
        *Q_LEARNING_CHECKPOINTS.values(),
    ]

    missing_paths = [
        path for path in required_paths if not path.is_file()
    ]

    if missing_paths:
        missing = "\n".join(f"  - {path}" for path in missing_paths)
        raise FileNotFoundError(
            f"Required policy checkpoints are missing:\n{missing}"
        )

    print("Starting M88 matched policy comparison...")
    print(f"Scenario seeds: {DEFAULT_SCENARIO_SEEDS}")
    print(f"Episodes per seed: {EPISODES_PER_SEED}")
    print(f"Total scenarios: {len(DEFAULT_SCENARIO_SEEDS) * EPISODES_PER_SEED}")
    print("Policies: rule-based, random, imitation, DQN, Q-learning")

    report = evaluate_all_policies(
        imitation_checkpoint_path=IMITATION_CHECKPOINT,
        dqn_checkpoint_path=DQN_CHECKPOINT,
        q_learning_checkpoint_paths=Q_LEARNING_CHECKPOINTS,
        scenario_seeds=DEFAULT_SCENARIO_SEEDS,
        episodes_per_seed=EPISODES_PER_SEED,
        resources_per_episode=RESOURCES_PER_EPISODE,
        episode_steps=EPISODE_STEPS,
        fixed_delta_time=FIXED_DELTA_TIME,
        run_provenance=collect_run_provenance(),
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nReport saved to: {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")

    print("\nPolicy summaries:")
    for policy_name, policy_data in report["policies"].items():
        print(f"\n{policy_name}")
        print(
            json.dumps(
                policy_data.get("summary", {}),
                indent=2,
            )
        )

    print("\nIntegrity checks:")
    print(json.dumps(report["integrity"], indent=2))


if __name__ == "__main__":
    main()
