from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


# ---------------------------------------------------------------------------
# Per-question granularity
# ---------------------------------------------------------------------------

class QuestionGrade(BaseModel):
    """Grade for a single interview question-answer pair."""
    question: str                    # The question that was asked
    candidate_answer: str            # What the candidate said
    accuracy: int                    # 1–3: 1=incorrect, 2=partial, 3=correct
    reasoning: str                   # Why this accuracy score was given


# ---------------------------------------------------------------------------
# Overall scores — mirrors ground_truth_overall schema exactly
# ---------------------------------------------------------------------------

class ScoreField(BaseModel):
    score: int


class QuestionCounts(BaseModel):
    total_asked: int
    answered: int
    unanswered: int


class AnswerCorrectness(BaseModel):
    correct: int
    incorrect: int
    unanswered: int


class OverallGrade(BaseModel):
    technical_ability: ScoreField       # 1–5
    confidence: ScoreField              # 1–5
    relevance_of_answers: ScoreField    # 1–5
    role_fit: ScoreField                # 0–100 (percentage)
    overall: ScoreField                 # 1–5
    question_counts: QuestionCounts
    answer_correctness: AnswerCorrectness


# ---------------------------------------------------------------------------
# Top-level evaluation response
# ---------------------------------------------------------------------------

class TranscriptGradingResult(BaseModel):
    """Full grading result — matches the ground_truth schema."""
    session_id: Optional[str] = None
    graded_at: datetime = None

    ground_truth_overall: OverallGrade
    ground_truth_per_question: List[QuestionGrade]  # extended with detail fields

    def __init__(self, **data):
        if "graded_at" not in data or data["graded_at"] is None:
            data["graded_at"] = datetime.utcnow()
        super().__init__(**data)
