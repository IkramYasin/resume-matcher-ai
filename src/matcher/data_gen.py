"""Deterministic synthetic data generator for the resume-matcher-ai project."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CITIES = [
    "Karachi", "Lahore", "Islamabad", "Quetta", "Peshawar", "Multan",
    "Faisalabad", "Hyderabad", "Rawalpindi", "Turbat", "Gwadar", "Sukkur",
]
SKILL_VARIANTS = {
    "Python": ["Python", "python ", "PYTHON"],
    "JavaScript": ["JavaScript", "javascript ", "JS"],
    "Node.js": ["Node.js", "NodeJS", "node js"],
    "SQL": ["SQL", "sql ", "Sql"],
    "Machine Learning": ["Machine Learning", "machine learning", "ML"],
    "Data Analysis": ["Data Analysis", "data analysis", "DataAnalytics"],
    "Dart": ["Dart", "dart "],
    "Flutter": ["Flutter", "flutter "],
    "FastAPI": ["FastAPI", "fastapi"],
    "Git": ["Git", "git "],
    "HTML": ["HTML", "html"],
    "CSS": ["CSS", "css "],
}
JOB_TEMPLATES = [
    ("Python Developer", ["Python", "Git"], ["FastAPI", "SQL"]),
    ("Frontend Developer", ["JavaScript", "HTML", "CSS"], ["Git", "Python"]),
    ("Backend Developer", ["Python", "SQL"], ["FastAPI", "Node.js"]),
    ("Machine Learning Intern", ["Python", "Machine Learning"], ["Data Analysis", "SQL"]),
    ("Data Analyst", ["Python", "SQL", "Data Analysis"], ["Machine Learning", "Git"]),
    ("Flutter Developer", ["Dart", "Flutter"], ["Git", "SQL"]),
    ("Full Stack Developer", ["JavaScript", "Node.js", "SQL"], ["HTML", "CSS"]),
    ("AI Research Assistant", ["Python", "Machine Learning"], ["Data Analysis", "FastAPI"]),
]


def _timestamp(rng: random.Random, start: datetime, end: datetime) -> str:
    seconds = int((end - start).total_seconds())
    value = start + timedelta(seconds=rng.randint(0, seconds))
    return value.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def generate_dataset(seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    """Return 300 candidates, 60 jobs and 1,200 applications deterministically."""
    rng = random.Random(seed)
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end = datetime(2025, 6, 30, 23, 59, 59, tzinfo=timezone.utc)
    canonical_skills = list(SKILL_VARIANTS)

    candidates = []
    for number in range(1, 301):
        years_exp = rng.choices(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            weights=[18, 16, 15, 12, 10, 8, 7, 6, 4, 4],
            k=1,
        )[0]
        skill_count = rng.randint(1, 6) if years_exp == 0 else rng.randint(2, 8)
        chosen = rng.sample(canonical_skills, min(skill_count, len(canonical_skills)))
        raw_skills = [rng.choice(SKILL_VARIANTS[skill]) for skill in chosen]
        name = f"Candidate {number:03d}"
        resume_text = (
            f"{name} is a {'fresh graduate' if years_exp == 0 else f'professional with {years_exp} years of experience'}. "
            f"Skills include {', '.join(raw_skills)}. "
            "Interested in software development and practical technology projects."
        )
        candidates.append({
            "candidate_id": f"C{number:04d}",
            "city": rng.choice(CITIES),
            "years_exp": years_exp,
            "raw_skills": raw_skills,
            "resume_text": resume_text,
        })

    jobs = []
    for number in range(1, 61):
        title, required, preferred = JOB_TEMPLATES[(number - 1) % len(JOB_TEMPLATES)]
        required_raw = [rng.choice(SKILL_VARIANTS[s]) for s in required]
        preferred_raw = [rng.choice(SKILL_VARIANTS[s]) for s in preferred]
        jobs.append({
            "job_id": f"J{number:03d}",
            "title": title if number <= len(JOB_TEMPLATES) else f"{title} {((number - 1) // len(JOB_TEMPLATES) + 1)}",
            "required_skills": required_raw,
            "preferred_skills": preferred_raw,
            "created_at": _timestamp(rng, start, end),
        })

    all_pairs = [(c["candidate_id"], j["job_id"]) for c in candidates for j in jobs]
    selected_pairs = rng.sample(all_pairs, 1200)
    applications = []
    for number, (candidate_id, job_id) in enumerate(selected_pairs, start=1):
        applications.append({
            "application_id": f"A{number:05d}",
            "candidate_id": candidate_id,
            "job_id": job_id,
            "applied_at": _timestamp(rng, start, end),
            "shortlisted": rng.choices([0, 1], weights=[72, 28], k=1)[0],
        })

    return {
        "candidates": candidates,
        "jobs": jobs,
        "applications": applications,
    }


def write_dataset(dataset: dict[str, list[dict[str, Any]]], output_dir: str | Path) -> None:
    """Write deterministic JSON Lines files to output_dir."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("candidates", "jobs", "applications"):
        output_file = destination / f"{name}.jsonl"
        with output_file.open("w", encoding="utf-8", newline="\n") as handle:
            for record in dataset[name]:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the internship's synthetic resume-matching dataset.")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed (default: 42).")
    parser.add_argument("--output", default="data/synthetic", help="Output directory (default: data/synthetic).")
    args = parser.parse_args()
    dataset = generate_dataset(seed=args.seed)
    write_dataset(dataset, args.output)
    print(
        f"Generated {len(dataset['candidates'])} candidates, "
        f"{len(dataset['jobs'])} jobs and {len(dataset['applications'])} applications "
        f"in {args.output} (seed={args.seed})."
    )


if __name__ == "__main__":
    main()
