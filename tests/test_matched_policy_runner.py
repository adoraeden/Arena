from scripts.run_matched_policy_evaluation import collect_run_provenance


def test_run_provenance_records_dependency_environment():
    provenance = collect_run_provenance()

    assert provenance["python_version"]
    assert provenance["platform"]
    assert provenance["numpy_version"]
    assert provenance["dependency_versions"]
    assert any(
        package["name"].casefold() == "numpy"
        and package["version"] == provenance["numpy_version"]
        for package in provenance["dependency_versions"]
    )
