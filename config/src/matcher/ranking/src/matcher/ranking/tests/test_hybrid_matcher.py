from matcher.ranking.hybrid_matcher import RankingConfig, score_candidate


def test_mandatory_cap_triggers_below_threshold():
    cfg = RankingConfig()
    out = score_candidate(
        candidate_skills=["python"],
        mandatory_skills=["python", "fastapi", "sql", "pytest"],
        preferred_skills=["docker"],
        resume_text="python fastapi sql pytest docker backend engineer",
        job_text="python fastapi sql pytest docker backend engineer",
        experience_alignment=1.0,
        config=cfg,
    )
    assert out["breakdown"]["mandatory_skill_coverage"] == 0.25
    assert out["capped_by_mandatory_guardrail"] is True
    assert out["score"] <= 55.0
    assert out["missing_required_skills"] == ["fastapi", "pytest", "sql"]


def test_score_bounds_and_breakdown():
    out = score_candidate(
        candidate_skills=["python", "fastapi", "sql", "pytest", "docker"],
        mandatory_skills=["python", "fastapi", "sql", "pytest"],
        preferred_skills=["docker"],
        resume_text="Built FastAPI services with Python, SQL, Pytest, and Docker.",
        job_text="Looking for Python, FastAPI, SQL, Pytest, and Docker.",
        experience_alignment=0.9,
        config=RankingConfig(),
    )
    assert 0.0 <= out["score"] <= 100.0
    assert out["capped_by_mandatory_guardrail"] is False
    assert out["missing_required_skills"] == []
    assert set(out["breakdown"].keys()) == {
        "mandatory_skill_coverage",
        "preferred_skill_coverage",
        "text_similarity_cosine",
        "experience_alignment",
    }
