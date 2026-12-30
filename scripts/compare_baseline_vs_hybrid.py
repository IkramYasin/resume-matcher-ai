import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import ndcg_score

from src.matcher.ranking.hybrid_matcher import HybridMatcher

EVAL_PATH = Path("data/eval/golden_eval_v1.0.jsonl")


def precision_at_k(relevances: List[int], k: int = 5, threshold: int = 2) -> float:
    top_k = relevances[:k]
    if not top_k:
        return 0.0
    return sum(1 for r in top_k if r >= threshold) / len(top_k)


def load_eval_pairs() -> List[Dict]:
    if EVAL_PATH.exists():
        with EVAL_PATH.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    # Fallback sample benchmark (replace/extend with your full golden_eval_v1.0.jsonl)
    return [
        {
            "job_id": "job_backend_py",
            "job_text": "Junior Python FastAPI SQL Pytest REST API backend engineer",
            "required_skills": ["python", "fastapi", "sql", "pytest"],
            "preferred_skills": ["docker"],
            "required_years": 1,
            "candidate_text": "Built REST APIs with Python FastAPI SQL Pytest and Docker",
            "candidate_years": 1,
            "relevance": 3,
        },
        {
            "job_id": "job_backend_py",
            "job_text": "Junior Python FastAPI SQL Pytest REST API backend engineer",
            "required_skills": ["python", "fastapi", "sql", "pytest"],
            "preferred_skills": ["docker"],
            "required_years": 1,
            "candidate_text": "Built REST microservices using Python Flask SQL and Pytest",
            "candidate_years": 1,
            "relevance": 2,
        },
        {
            "job_id": "job_backend_py",
            "job_text": "Junior Python FastAPI SQL Pytest REST API backend engineer",
            "required_skills": ["python", "fastapi", "sql", "pytest"],
            "preferred_skills": ["docker"],
            "required_years": 1,
            "candidate_text": "Python data analyst using Pandas NumPy Jupyter notebooks",
            "candidate_years": 1,
            "relevance": 1,
        },
        {
            "job_id": "job_backend_py",
            "job_text": "Junior Python FastAPI SQL Pytest REST API backend engineer",
            "required_skills": ["python", "fastapi", "sql", "pytest"],
            "preferred_skills": ["docker"],
            "required_years": 1,
            "candidate_text": "Backend Engineer with Java Spring Boot Oracle DB Maven",
            "candidate_years": 3,
            "relevance": 0,
        },
        {
            "job_id": "job_backend_py",
            "job_text": "Junior Python FastAPI SQL Pytest REST API backend engineer",
            "required_skills": ["python", "fastapi", "sql", "pytest"],
            "preferred_skills": ["docker"],
            "required_years": 1,
            "candidate_text": "Python FastAPI developer with SQL REST APIs and unit testing",
            "candidate_years": 2,
            "relevance": 3,
        },
    ]


def main() -> None:
    matcher = HybridMatcher()
    pairs = load_eval_pairs()

    y_true = [p["relevance"] for p in pairs]
    base_scores = [
        matcher.score_baseline_keyword(
            candidate_text=p["candidate_text"],
            job_text=p["job_text"],
            required_skills=p["required_skills"],
        )
        for p in pairs
    ]
    hybrid_scores = [
        matcher.score_pair(
            candidate_text=p["candidate_text"],
            job_text=p["job_text"],
            required_skills=p["required_skills"],
            preferred_skills=p.get("preferred_skills", []),
            candidate_years=p.get("candidate_years", 0.0),
            required_years=p.get("required_years", 0.0),
        )["score"]
        for p in pairs
    ]

    base_order = [y_true[i] for i in np.argsort(base_scores)[::-1]]
    hybrid_order = [y_true[i] for i in np.argsort(hybrid_scores)[::-1]]

    print("| Model | Precision@5 | NDCG@10 |")
    print("| :--- | :---: | :---: |")
    print(f"| Baseline (Keyword Overlap) | {precision_at_k(base_order, 5):.3f} | {ndcg_score([y_true], [base_scores], k=10):.3f} |")
    print(f"| Hybrid Matcher (Config + TF-IDF) | {precision_at_k(hybrid_order, 5):.3f} | {ndcg_score([y_true], [hybrid_scores], k=10):.3f} |")


if __name__ == "__main__":
    main()