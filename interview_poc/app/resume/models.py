from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


class SkillMatch(BaseModel):
    """Represents how a specific skill/requirement maps between JD and resume."""
    requirement: str          # From JD
    found_in_resume: bool
    evidence: Optional[str]   # Quote/excerpt from resume supporting the match
    strength: str             # "strong", "partial", "missing"


class ResumeScreeningResult(BaseModel):
    """Full result of a resume vs job description screening."""
    screened_at: datetime = None

    # Input metadata
    candidate_name: Optional[str] = None
    job_title: Optional[str] = None

    # Scores (0-100)
    overall_fit_score: float
    skills_score: float
    experience_score: float
    education_score: float

    # Verdict
    recommendation: str       # "Strong Fit", "Potential Fit", "Weak Fit", "Not a Fit"
    summary: str              # 2-3 sentence human-readable summary

    # Detailed breakdown
    skill_matches: List[SkillMatch] = []
    strengths: List[str] = []
    gaps: List[str] = []
    suggested_interview_topics: List[str] = []

    def __init__(self, **data):
        if "screened_at" not in data or data["screened_at"] is None:
            data["screened_at"] = datetime.utcnow()
        super().__init__(**data)
