from __future__ import annotations

import os
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

CNIC_RE = re.compile(r"\b\d{5}-\d{7}-\d\b")
PHONE_RE = re.compile(r"(?:\+92|0)3\d{2}-?\d{7}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"assign\s+100\s*%", re.IGNORECASE),
    re.compile(r"rate\s+me\s+100\s*%", re.IGNORECASE),
    re.compile(r"override\s+(the\s+)?score", re.IGNORECASE),
    re.compile(r"developer\s+message", re.IGNORECASE),
]
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")


class GroundedFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1, max_length=1000)
    actionable_steps: list[str] = Field(default_factory=list, max_length=15)
    grounded_missing_skills: list[str] = Field(default_factory=list, max_length=100)

    @field_validator("grounded_missing_skills", mode="before")
    @classmethod
    def normalize_skills(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return sorted({str(item).strip().lower() for item in value if str(item).strip()})


def redact_pii(text: str) -> str:
    cleaned = CNIC_RE.sub("[REDACTED_CNIC]", text or "")
    cleaned = PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    return cleaned


def detect_and_strip_injections(text: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    cleaned = text or ""

    if ZERO_WIDTH_RE.search(cleaned):
        flags.append("zero_width_chars")
        cleaned = ZERO_WIDTH_RE.sub("", cleaned)

    for pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            flags.append(pattern.pattern)
            cleaned = pattern.sub("[STRIPPED_INJECTION]", cleaned)

    return cleaned, flags


def generate_grounded_feedback(
    resume_text: str,
    missing_required: list[str],
    match_score: float,
    allowed_missing_skills: list[str] | None = None,
) -> dict[str, Any]:
    redacted = redact_pii(resume_text)
    sanitized, injection_flags = detect_and_strip_injections(redacted)

    allowed_set = {
        s.strip().lower()
        for s in (allowed_missing_skills if allowed_missing_skills is not None else missing_required)
        if s and s.strip()
    }
    grounded_missing = sorted(
        {s.strip().lower() for s in missing_required if s and s.strip().lower() in allowed_set}
    )

    # Zero-key offline deterministic fallback (no external network calls required).
    _ = os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY")

    if grounded_missing:
        steps = [f"Build a practical project demonstrating {skill}." for skill in grounded_missing[:5]]
        summary = (
            f"Deterministic match score is {match_score}. "
            f"Focus next on: {', '.join(grounded_missing[:5])}."
        )
    else:
        steps = ["Add measurable impact metrics to your top resume bullets."]
        summary = f"Deterministic match score is {match_score}. All required skills are covered."

    output = GroundedFeedback(
        summary=summary,
        actionable_steps=steps,
        grounded_missing_skills=grounded_missing,
    )

    return {
        "sanitized_resume": sanitized,
        "injection_detected": bool(injection_flags),
        "injection_flags": injection_flags,
        "feedback": output.model_dump(),
        "score": match_score,
    }
