from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Seniority = Literal["intern", "junior", "mid", "senior"]
SENIORITY_ORDER: dict[str, int] = {"intern": 0, "junior": 1, "mid": 2, "senior": 3}


class JobPosting(BaseModel):
    id: str
    title: str
    company: str
    location: str
    seniority: Seniority
    min_years: float = 0.0
    employment_type: str = "full_time"
    salary_lpa: float | None = None
    skills: list[str] = Field(default_factory=list)
    description: str
    cluster: str = ""

    @field_validator("skills")
    @classmethod
    def _clean_skills(cls, v: list[str]) -> list[str]:
        seen: dict[str, str] = {}
        for skill in v:
            seen.setdefault(skill.strip().lower(), skill.strip())
        return list(seen.values())

    def to_document(self) -> str:
        return (
            f"{self.title} at {self.company}. "
            f"{self.seniority} role, {self.employment_type.replace('_', ' ')} in {self.location}. "
            f"Skills: {', '.join(self.skills)}. "
            f"{self.description}"
        )


class CandidateProfile(BaseModel):
    headline: str = ""
    wants: str = ""
    skills: list[str] = Field(default_factory=list)
    years_experience: float = 0.0
    seniority: Seniority = "intern"
    locations_ok: list[str] = Field(default_factory=list)
    must_avoid: list[str] = Field(default_factory=list)

    def to_query(self) -> str:
        parts = [self.headline, self.wants, "Skills: " + ", ".join(self.skills)]
        if self.locations_ok:
            parts.append("Locations: " + ", ".join(self.locations_ok))
        return ". ".join(p for p in parts if p.strip())


class MatchResult(BaseModel):
    id: str
    title: str
    company: str
    location: str
    seniority: Seniority
    score: float
    retrieval_score: float
    rerank_score: float
    reason: str
    signals: dict[str, float] = Field(default_factory=dict)
    skills: list[str] = Field(default_factory=list)


class RerankItem(BaseModel):
    """One row of the LLM re-ranking response."""

    id: str
    score: float = Field(ge=0.0, le=10.0)
    reason: str = Field(min_length=1, max_length=240)


class RerankResponse(BaseModel):
    items: list[RerankItem]
