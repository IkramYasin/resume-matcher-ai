"""Tests for deterministic synthetic data generation."""

from matcher.data_gen import generate_dataset, write_dataset


def test_generate_dataset_is_reproducible():
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=42)
    assert run1 == run2


def test_dataset_has_required_record_counts():
    dataset = generate_dataset(seed=42)
    assert len(dataset["candidates"]) == 300
    assert len(dataset["jobs"]) == 60
    assert len(dataset["applications"]) == 1200


def test_written_files_are_byte_identical(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_dataset(generate_dataset(seed=42), first)
    write_dataset(generate_dataset(seed=42), second)

    for filename in ("candidates.jsonl", "jobs.jsonl", "applications.jsonl"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()


def test_application_references_exist():
    dataset = generate_dataset(seed=42)
    candidate_ids = {item["candidate_id"] for item in dataset["candidates"]}
    job_ids = {item["job_id"] for item in dataset["jobs"]}
    for application in dataset["applications"]:
        assert application["candidate_id"] in candidate_ids
        assert application["job_id"] in job_ids
        assert application["shortlisted"] in (0, 1)
