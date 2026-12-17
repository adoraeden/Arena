
import json

import pytest

from scripts import analyze_imitation_policy_evaluation as analysis


def create_seed_result(
    seed: int,
    rule_resources: float,
    neural_resources: float,
) -> dict:
    """Create a small example of one seed's evaluation results."""
    def summary(resources: float) -> dict:
        return {
            "average_resources_per_agent": resources,
            "average_fitness": resources + 10,
            "average_final_energy": 90.0,
            "average_survival_time": 10.0,
            "average_survivors": 5.0,
            "average_survival_rate": 1.0,
        }

    return {
        "seed": seed,
        "rule_based": summary(rule_resources),
        "imitation_neural": summary(neural_resources),
    }


def test_calculate_statistics_returns_mean_and_sample_sd():
    result = analysis.calculate_statistics([10, 12, 14])

    assert result["mean"] == pytest.approx(12.0)
    assert result["sample_sd"] == pytest.approx(2.0)


def test_policy_statistics_compare_both_policies():
    results = [
        create_seed_result(42, 20.0, 25.0),
        create_seed_result(123, 22.0, 28.0),
        create_seed_result(7, 24.0, 30.0),
    ]

    statistics = analysis.calculate_policy_statistics(results)

    assert (
        statistics["rule_based"]["average_resources_per_agent"]["mean"]
        == pytest.approx(22.0)
    )

    assert (
        statistics["imitation_neural"][
            "average_resources_per_agent"
        ]["mean"]
        == pytest.approx(27.6666666667)
    )


def test_seed_comparisons_calculate_improvement():
    results = [
        create_seed_result(42, 20.0, 25.0),
    ]

    comparisons = analysis.create_seed_comparisons(results)

    assert comparisons[0]["seed"] == 42
    assert comparisons[0]["resource_difference"] == pytest.approx(5.0)
    assert (
        comparisons[0]["resource_improvement_percent"]
        == pytest.approx(25.0)
    )


def test_load_results_reads_saved_seed_results(
    tmp_path,
    monkeypatch,
):
    results = [
        create_seed_result(42, 20.0, 25.0),
        create_seed_result(123, 22.0, 28.0),
    ]

    report_path = tmp_path / "results.json"
    report_path.write_text(
        json.dumps({
            "seeds": [42, 123],
            "results": results,
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        analysis,
        "AGGREGATE_PATH",
        report_path,
    )

    seeds, loaded_results = analysis.load_results()

    assert seeds == [42, 123]
    assert len(loaded_results) == 2


def test_load_results_rejects_mismatched_seeds(
    tmp_path,
    monkeypatch,
):
    report_path = tmp_path / "invalid.json"
    report_path.write_text(
        json.dumps({
            "seeds": [42, 123],
            "results": [
                create_seed_result(42, 20.0, 25.0),
                create_seed_result(99, 22.0, 28.0),
            ],
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        analysis,
        "AGGREGATE_PATH",
        report_path,
    )

    with pytest.raises(ValueError, match="do not match"):
        analysis.load_results()
