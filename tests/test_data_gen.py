from __future__ import annotations

import json
from pathlib import Path

from src.matcher.data_gen import generate_synthetic_data


def _read_bytes(directory: Path) -> dict[str, bytes]:
    return {
        name: (directory / name).read_bytes()
        for name in ("candidates.jsonl", "jobs.jsonl", "outcomes.jsonl")
    }


def test_synthetic_data_determinism_and_counts(tmp_path: Path) -> None:
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"

    generate_synthetic_data(output_dir=str(run1), seed=42)
    generate_synthetic_data(output_dir=str(run2), seed=42)

    bytes1 = _read_bytes(run1)
    bytes2 = _read_bytes(run2)
    assert bytes1 == bytes2

    candidates = [json.loads(line) for line in (run1 / "candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    jobs = [json.loads(line) for line in (run1 / "jobs.jsonl").read_text(encoding="utf-8").splitlines()]
    outcomes = [json.loads(line) for line in (run1 / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()]

    assert len(candidates) == 300
    assert len(jobs) == 60
    assert len(outcomes) == 1200
