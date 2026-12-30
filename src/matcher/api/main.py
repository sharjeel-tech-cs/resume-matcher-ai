from contextlib import asynccontextmanager
import time
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_RESUME_BYTES = 50 * 1024


class MatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_resume: str = Field(default="", max_length=50_000)
    candidate_years_exp: float | None = Field(default=None, ge=0, le=60)
    job_title: str = Field(default="", max_length=300)
    candidate_skills: list[str] = Field(default_factory=list, max_length=100)
    required_skills: list[str] = Field(default_factory=list, max_length=100)
    preferred_skills: list[str] = Field(default_factory=list, max_length=100)

    @field_validator("candidate_resume")
    @classmethod
    def validate_resume_size(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_RESUME_BYTES:
            raise ValueError("candidate_resume exceeds 50KB limit")
        return value


class MatchResponse(BaseModel):
    score: float
    matched_required: list[str]
    missing_required: list[str]
    model_version: str
    latency_ms: float
    request_id: str


def _normalize_skills(skills: list[str]) -> set[str]:
    return {
        cleaned
        for s in skills
        if (cleaned := str(s).strip().lower())
    }


def _compute_match(
    candidate_skills: list[str],
    required_skills: list[str],
    preferred_skills: list[str],
    matcher: Any | None = None,
) -> tuple[float, list[str], list[str]]:
    cand = _normalize_skills(candidate_skills)
    req = _normalize_skills(required_skills)
    pref = _normalize_skills(preferred_skills)

    matched_req = cand & req
    missing_req = req - cand
    matched_pref = cand & pref

    req_ratio = (len(matched_req) / len(req)) if req else 1.0
    pref_ratio = (len(matched_pref) / len(pref)) if pref else 1.0

    base_score = (req_ratio * 75.0) + (pref_ratio * 25.0)
    if matcher is not None and hasattr(matcher, "score"):
        try:
            extra = matcher.score(candidate_skills, required_skills, preferred_skills)
            if isinstance(extra, (int, float)):
                base_score = (base_score + float(extra)) / 2.0
        except Exception:
            pass

    return round(base_score, 1), sorted(matched_req), sorted(missing_req)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_version = "hybrid-v1.0"
    app.state.matcher = object()
    yield


app = FastAPI(title="Resume Matcher API", version="1.0.0", lifespan=lifespan)


@app.get("/healthz")
def healthz(request: Request) -> dict[str, str]:
    return {
        "status": "ok",
        "model_version": getattr(request.app.state, "model_version", "hybrid-v1.0"),
    }


@app.post("/api/v1/match", response_model=MatchResponse)
def match_resume(payload: MatchRequest, request: Request) -> MatchResponse:
    start = time.perf_counter()
    matcher = getattr(request.app.state, "matcher", None)
    model_version = getattr(request.app.state, "model_version", "hybrid-v1.0")

    score, matched_required, missing_required = _compute_match(
        candidate_skills=payload.candidate_skills,
        required_skills=payload.required_skills,
        preferred_skills=payload.preferred_skills,
        matcher=matcher,
    )
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    return MatchResponse(
        score=score,
        matched_required=matched_required,
        missing_required=missing_required,
        model_version=model_version,
        latency_ms=latency_ms,
        request_id=f"req_{uuid4().hex[:8]}",
    )
