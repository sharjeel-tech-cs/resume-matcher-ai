from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path


def generate_synthetic_data(output_dir: str = "data/synthetic", seed: int = 42) -> None:
    rng = random.Random(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    skills = ["python", "sql", "nlp", "pytorch", "docker", "fastapi", "aws"]
    aliases = {"python": "PyThOn ", "sql": "SQL", "nlp": "Natural Language Processing"}
    start_date = datetime(2026, 1, 1)

    candidates = []
    for i in range(300):
        sparse = rng.random() < 0.2
        raw_skills = [] if sparse else rng.sample(skills, k=rng.randint(1, 4))
        noisy_skills = [aliases.get(s, s) if rng.random() < 0.35 else s for s in raw_skills]
        candidates.append(
            {
                "candidate_id": f"cand_{i:04d}",
                "years_exp": 0 if sparse else rng.randint(0, 10),
                "skills": noisy_skills,
            }
        )

    jobs = []
    for j in range(60):
        jobs.append(
            {
                "job_id": f"job_{j:03d}",
                "min_years_exp": rng.choice([0, 1, 2, 3, 5, 7]),
                "required_skills": rng.sample(skills, k=rng.randint(2, 4)),
            }
        )

    outcomes = []
    for k in range(1200):
        cand = candidates[rng.randrange(len(candidates))]
        job = jobs[rng.randrange(len(jobs))]
        day_offset = rng.randint(0, 180)
        outcomes.append(
            {
                "application_id": f"app_{k:04d}",
                "candidate_id": cand["candidate_id"],
                "job_id": job["job_id"],
                "applied_at": (start_date + timedelta(days=day_offset)).strftime("%Y-%m-%d"),
                "hired": rng.random() < 0.18,
            }
        )

    for name, rows in [
        ("candidates.jsonl", candidates),
        ("jobs.jsonl", jobs),
        ("outcomes.jsonl", outcomes),
    ]:
        with (out_path / name).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    generate_synthetic_data()
