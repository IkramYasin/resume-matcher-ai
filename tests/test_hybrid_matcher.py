from src.matcher.ranking.hybrid_matcher import HybridMatcher


def test_mandatory_cap_applied_when_below_50_percent():
    matcher = HybridMatcher()
    result_low = matcher.score_pair(
        candidate_text="Backend engineer building APIs with Python FastAPI PostgreSQL Docker AWS",
        job_text="Backend engineer building APIs with Python FastAPI PostgreSQL Docker AWS",
        candidate_skills=["python", "aws", "redis"],
        required_skills=["python", "fastapi", "postgresql", "docker"],  # 1/4 = 25% (< 50%)
        preferred_skills=["aws", "redis"],  # 2/2 = 100% preferred
        candidate_years=5,
        required_years=2,
    )
    # Uncapped = 0.55*0.25 + 0.20*1.0 + 0.15*1.0 + 0.10*1.0 = 58.75 -> capped at 55.0
    assert result_low["cap_applied"] is True
    assert result_low["score"] == 55.0


def test_score_bounds_ideal_and_empty():
    matcher = HybridMatcher()
    ideal = matcher.score_pair(
        candidate_text="Python FastAPI PostgreSQL Docker AWS backend engineer",
        job_text="Python FastAPI PostgreSQL Docker AWS backend engineer",
        candidate_skills=["python", "fastapi", "postgresql", "docker", "aws"],
        required_skills=["python", "fastapi", "postgresql", "docker"],
        preferred_skills=["aws"],
        candidate_years=3,
        required_years=2,
    )
    empty = matcher.score_pair(
        candidate_text="",
        job_text="Python FastAPI SQL",
        candidate_skills=[],
        required_skills=["python", "fastapi", "sql"],
        preferred_skills=[],
        candidate_years=0,
        required_years=2,
    )
    assert 0.0 <= ideal["score"] <= 100.0
    assert ideal["cap_applied"] is False
    assert 0.0 <= empty["score"] <= 100.0
    assert empty["score"] == 0.0


def test_component_breakdown_sums_cleanly():
    matcher = HybridMatcher()
    res = matcher.score_pair(
        candidate_text="Python Flask SQL REST APIs",
        job_text="Python FastAPI SQL Pytest REST APIs",
        candidate_skills=["python", "sql"],
        required_skills=["python", "fastapi", "sql", "pytest"],
        preferred_skills=["docker"],
        candidate_years=1,
        required_years=1,
    )
    breakdown_sum = sum(res["score_breakdown"].values())
    assert 0.0 <= breakdown_sum <= 100.0
    for val in res["score_breakdown"].values():
        assert 0.0 <= val <= 100.0


def test_matched_and_missing_required_skills():
    matcher = HybridMatcher()
    res = matcher.score_pair(
        candidate_text="Python and SQL developer",
        job_text="Python FastAPI SQL Docker",
        candidate_skills=["python", "sql"],
        required_skills=["python", "fastapi", "sql", "docker"],
    )
    assert res["matched_required"] == ["python", "sql"]
    assert res["missing_required"] == ["docker", "fastapi"]