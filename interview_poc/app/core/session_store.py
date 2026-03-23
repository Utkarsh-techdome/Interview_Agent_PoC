from typing import Dict, Optional
from app.core.models import SessionTranscript, SessionEvaluation
from datetime import datetime
import uuid


class SessionStore:
    """
    Simple in-memory store for active interview sessions.
    Replace with Redis or DB for production.
    """

    def __init__(self):
        self._transcripts: Dict[str, SessionTranscript] = {}
        self._evaluations: Dict[str, SessionEvaluation] = {}

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        self._transcripts[session_id] = SessionTranscript(
            session_id=session_id,
            started_at=datetime.utcnow()
        )
        return session_id

    def get_transcript(self, session_id: str) -> Optional[SessionTranscript]:
        return self._transcripts.get(session_id)

    def save_evaluation(self, evaluation: SessionEvaluation):
        self._evaluations[evaluation.session_id] = evaluation

    def get_evaluation(self, session_id: str) -> Optional[SessionEvaluation]:
        return self._evaluations.get(session_id)

    def end_session(self, session_id: str):
        transcript = self._transcripts.get(session_id)
        if transcript:
            transcript.ended_at = datetime.utcnow()

    def list_sessions(self):
        return list(self._transcripts.keys())


# Singleton instance shared across the app
session_store = SessionStore()
