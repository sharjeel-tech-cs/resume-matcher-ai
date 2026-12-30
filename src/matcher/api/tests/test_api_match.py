from fastapi.testclient import TestClient

from src.matcher.api.main import app


def test_healthz():
    with TestClient(app) as client:
        res = client.get("/healthz")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert "model_version" in data


def test_match_happy_path():
    payload = {
        "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI",
        "candidate_years_exp": 1.5,
        "job_title": "Junior AI Engineer",
        "candidate_skills": [" Python ", "SQL", "FastAPI"],
        "required_skills": ["python", "fastapi", "sql", "docker"],
        "preferred_skills": ["pytest", "redis"],
    }
    with TestClient(app) as client:
        res = client.post("/api/v1/match", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["matched_required"] == ["fastapi", "python", "sql"]
        assert data["missing_required"] == ["docker"]
        assert data["model_version"] == "hybrid-v1.0"
        assert data["request_id"].startswith("req_")
        assert isinstance(data["latency_ms"], float)


def test_match_empty_skills():
    with TestClient(app) as client:
        res = client.post("/api/v1/match", json={})
        assert res.status_code == 200
        assert res.json()["score"] == 100.0


def test_match_rejects_oversized_skills_422():
    payload = {"required_skills": [f"skill_{i}" for i in range(101)]}
    with TestClient(app) as client:
        res = client.post("/api/v1/match", json=payload)
        assert res.status_code == 422


def test_match_rejects_oversized_resume_422():
    payload = {"candidate_resume": "a" * (50 * 1024 + 1)}
    with TestClient(app) as client:
        res = client.post("/api/v1/match", json=payload)
        assert res.status_code == 422


def test_match_rejects_bad_types_422():
    payload = {"candidate_years_exp": -5}
    with TestClient(app) as client:
        res = client.post("/api/v1/match", json=payload)
        assert res.status_code == 422
