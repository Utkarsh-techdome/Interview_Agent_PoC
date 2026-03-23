from pydantic import BaseModel
from typing import Literal, List, Optional
from datetime import datetime


class TranscriptTurn(BaseModel):
    """A single turn in the conversation."""
    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime = None

    def __init__(self, **data):
        if "timestamp" not in data or data["timestamp"] is None:
            data["timestamp"] = datetime.utcnow()
        super().__init__(**data)


class SessionTranscript(BaseModel):
    """Full transcript for an interview session."""
    session_id: str
    turns: List[TranscriptTurn] = []
    started_at: datetime = None
    ended_at: Optional[datetime] = None

    def add_turn(self, role: str, content: str):
        self.turns.append(TranscriptTurn(role=role, content=content))

    def get_full_text(self) -> str:
        """Returns flat readable transcript."""
        lines = []
        for turn in self.turns:
            speaker = "Interviewer" if turn.role == "assistant" else "Candidate"
            lines.append(f"{speaker}: {turn.content}")
        return "\n".join(lines)

    def get_candidate_turns(self) -> List[TranscriptTurn]:
        return [t for t in self.turns if t.role == "user"]


class MCQOption(BaseModel):
    label: str        # "A", "B", "C", "D"
    text: str
    is_correct: bool


class MCQQuestion(BaseModel):
    question: str
    options: List[MCQOption]
    topic: str                    # e.g. "hallucination mitigation"
    correct_label: str            # "A", "B", "C", or "D"
    generated_from_turn: int      # index of candidate turn that triggered this


class MCQRubricResult(BaseModel):
    """Result of mapping a candidate's answer against an MCQ rubric."""
    session_id: str
    mcq: MCQQuestion
    candidate_answer_text: str    # what candidate actually said
    matched_option: Optional[str] # which option label their answer maps to
    is_correct: bool
    score: float                  # 0.0 or 1.0 for now, can be partial later
    reasoning: str                # why the evaluator scored it this way


class SessionEvaluation(BaseModel):
    """Full evaluation output for a completed session."""
    session_id: str
    transcript: SessionTranscript
    mcq_results: List[MCQRubricResult] = []
    total_score: float = 0.0
    max_score: float = 0.0
    percentage: float = 0.0

    def compute_scores(self):
        self.max_score = float(len(self.mcq_results))
        self.total_score = sum(r.score for r in self.mcq_results)
        self.percentage = (
            round((self.total_score / self.max_score) * 100, 1)
            if self.max_score > 0 else 0.0
        )
