from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "ranking.json"


@dataclass(frozen=True)
class RankingConfig:
    w_mandatory: float = 0.55
    w_preferred: float = 0.20
    w_text: float = 0.15
    w_experience: float = 0.10
    min_mandatory_coverage: float = 0.50
    score_cap: float = 55.0

    @classmethod
    def from_json(cls, path: Path = DEFAULT_CONFIG_PATH) -> RankingConfig:
        data = json.loads(path.read_text(encoding="utf-8"))
        weights = data["weights"]
        guardrail = data["guardrail"]
        return cls(
            w_mandatory=float(weights["mandatory_skill_coverage"]),
            w_preferred=float(weights["preferred_skill_coverage"]),
            w_text=float(weights["text_similarity_cosine"]),
            w_experience=float(weights["experience_alignment"]),
            min_mandatory_coverage=float(guardrail["min_mandatory_coverage"]),
            score_cap=float(guardrail["score_cap"]),
        )


def _ratio_coverage(required: set[str], present: set[str]) -> float:
    if not required:
        return 1.0
    return len(required & present) / len(required)


def _tfidf_cosine(resume_text: str, job_text: str) -> float:
    if not resume_text.strip() or not job_text.strip():
        return 0.0
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english")
    matrix = vec.fit_transform([resume_text, job_text])
    sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    return max(0.0, min(1.0, sim))


def score_candidate(
    *,
    candidate_skills: set[str] | list[str],
    mandatory_skills: set[str] | list[str],
    preferred_skills: set[str] | list[str],
    resume_text: str,
    job_text: str,
    experience_alignment: float,
    config: RankingConfig | None = None,
) -> dict[str, Any]:
    cfg = config or RankingConfig.from_json()
    cand = {s.strip().lower() for s in candidate_skills if s.strip()}
    mand = {s.strip().lower() for s in mandatory_skills if s.strip()}
    pref = {s.strip().lower() for s in preferred_skills if s.strip()}

    matched_mandatory = sorted(mand & cand)
    missing_mandatory = sorted(mand - cand)
    matched_preferred = sorted(pref & cand)

    mand_cov = _ratio_coverage(mand, cand)
    pref_cov = _ratio_coverage(pref, cand)
    text_sim = _tfidf_cosine(resume_text, job_text)
    exp_align = max(0.0, min(1.0, float(experience_alignment)))

    raw_score = (
        cfg.w_mandatory * mand_cov
        + cfg.w_preferred * pref_cov
        + cfg.w_text * text_sim
        + cfg.w_experience * exp_align
    ) * 100.0

    capped = False
    final_score = raw_score
    if mand_cov < cfg.min_mandatory_coverage and final_score > cfg.score_cap:
        final_score = cfg.score_cap
        capped = True

    final_score = round(max(0.0, min(100.0, final_score)), 4)

    return {
        "score": final_score,
        "capped_by_mandatory_guardrail": capped,
        "matched_skills": sorted(set(matched_mandatory + matched_preferred)),
        "missing_required_skills": missing_mandatory,
        "breakdown": {
            "mandatory_skill_coverage": round(mand_cov, 4),
            "preferred_skill_coverage": round(pref_cov, 4),
            "text_similarity_cosine": round(text_sim, 4),
            "experience_alignment": round(exp_align, 4),
        },
    }
