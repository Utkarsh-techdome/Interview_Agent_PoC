import asyncio
from typing import List

from app.core.models import (
    SessionTranscript, MCQRubricResult, SessionEvaluation
)
from app.mcq.generator import generate_mcq
from app.mcq.evaluator import evaluate_against_mcq


class MCQPipeline:
    """
    Listens to transcript turns and silently generates + evaluates MCQs
    after each substantive candidate answer.

    Design:
    - Only triggers on "user" turns (candidate speech)
    - Skips very short answers (likely filler like "yes", "okay")
    - Runs generation + evaluation as a background task so it never
      blocks the live conversation
    """

    MIN_ANSWER_LENGTH = 30  # characters — ignore very short turns

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.results: List[MCQRubricResult] = []
        self._turn_index = 0
        self._last_agent_question = ""  # track what the agent last asked

    def on_agent_turn(self, content: str):
        """Track the last thing the agent said — used as topic context."""
        self._last_agent_question = content

    async def on_candidate_turn(self, content: str):
        """
        Called whenever the candidate says something.
        Triggers background MCQ generation + evaluation if answer is substantial.
        """
        self._turn_index += 1

        if len(content) < self.MIN_ANSWER_LENGTH:
            print(f"[MCQ Pipeline] Skipping short turn (len={len(content)})")
            return

        # Run in background — don't block the conversation
        asyncio.create_task(
            self._process_turn(
                candidate_answer=content,
                topic_context=self._last_agent_question,
                turn_index=self._turn_index
            )
        )

    async def _process_turn(
        self,
        candidate_answer: str,
        topic_context: str,
        turn_index: int
    ):
        """Background task: generate MCQ then evaluate candidate's answer."""
        print(f"[MCQ Pipeline] Generating MCQ for turn {turn_index}...")

        mcq = await generate_mcq(
            candidate_answer=candidate_answer,
            topic_context=topic_context,
            turn_index=turn_index
        )

        if not mcq:
            print(f"[MCQ Pipeline] MCQ generation failed for turn {turn_index}")
            return

        print(f"[MCQ Pipeline] MCQ generated: '{mcq.topic}' — evaluating...")

        result = await evaluate_against_mcq(
            session_id=self.session_id,
            mcq=mcq,
            candidate_answer=candidate_answer
        )

        self.results.append(result)
        print(
            f"[MCQ Pipeline] Turn {turn_index} scored: "
            f"{'CORRECT' if result.is_correct else 'INCORRECT'} "
            f"({result.reasoning[:80]}...)"
        )

    def build_evaluation(self, transcript: SessionTranscript) -> SessionEvaluation:
        """Compile all MCQ results into a final SessionEvaluation."""
        evaluation = SessionEvaluation(
            session_id=self.session_id,
            transcript=transcript,
            mcq_results=self.results
        )
        evaluation.compute_scores()
        return evaluation
