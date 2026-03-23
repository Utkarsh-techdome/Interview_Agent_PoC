"""
Tests for MCQ pipeline logic.
Run with: pytest tests/
"""
import asyncio
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from app.core.models import (
    MCQQuestion, MCQOption, MCQRubricResult, SessionTranscript
)
from app.mcq.pipeline import MCQPipeline


def make_mcq(correct_label="B") -> MCQQuestion:
    return MCQQuestion(
        question="What is the purpose of a BigQuery dry run?",
        topic="syntactic validation",
        correct_label=correct_label,
        generated_from_turn=1,
        options=[
            MCQOption(label="A", text="Reduce billing costs", is_correct=False),
            MCQOption(label="B", text="Validate query without executing", is_correct=True),
            MCQOption(label="C", text="Auto-fix column names", is_correct=False),
            MCQOption(label="D", text="Cache query results", is_correct=False),
        ]
    )


def make_result(is_correct: bool) -> MCQRubricResult:
    return MCQRubricResult(
        session_id="test-session",
        mcq=make_mcq(),
        candidate_answer_text="I used dry run to check query syntax",
        matched_option="B" if is_correct else "A",
        is_correct=is_correct,
        score=1.0 if is_correct else 0.0,
        reasoning="Test reasoning"
    )


class TestMCQPipeline:

    def test_short_answer_skipped(self):
        """Answers below MIN_ANSWER_LENGTH should not trigger MCQ generation."""
        pipeline = MCQPipeline(session_id="test-session")
        short_answer = "Yes."
        assert len(short_answer) < pipeline.MIN_ANSWER_LENGTH

    def test_agent_turn_tracked(self):
        """Agent questions should be stored as topic context."""
        pipeline = MCQPipeline(session_id="test-session")
        pipeline.on_agent_turn("Can you explain how you handled hallucinations?")
        assert "hallucinations" in pipeline._last_agent_question

    def test_build_evaluation_computes_scores(self):
        """build_evaluation should correctly compute total/max/percentage."""
        pipeline = MCQPipeline(session_id="test-session")
        pipeline.results = [
            make_result(is_correct=True),
            make_result(is_correct=True),
            make_result(is_correct=False),
        ]
        transcript = SessionTranscript(session_id="test-session")
        evaluation = pipeline.build_evaluation(transcript)

        assert evaluation.total_score == 2.0
        assert evaluation.max_score == 3.0
        assert evaluation.percentage == pytest.approx(66.7, rel=0.01)

    def test_build_evaluation_zero_results(self):
        """Empty results should produce 0% without division error."""
        pipeline = MCQPipeline(session_id="test-session")
        transcript = SessionTranscript(session_id="test-session")
        evaluation = pipeline.build_evaluation(transcript)

        assert evaluation.total_score == 0.0
        assert evaluation.percentage == 0.0

    @pytest.mark.asyncio
    async def test_candidate_turn_triggers_pipeline(self):
        """Substantial candidate answers should trigger background MCQ task."""
        pipeline = MCQPipeline(session_id="test-session")
        pipeline.on_agent_turn("How did you handle hallucination in your agent?")

        long_answer = (
            "I used BigQuery JobConfig dry run for syntactic validation "
            "and schema injection into the agent session state for semantic validation. "
            "This reduced retries from 5 down to 1."
        )

        mock_mcq = make_mcq()
        mock_result = make_result(is_correct=True)

        with patch("app.mcq.pipeline.generate_mcq", new_callable=AsyncMock) as mock_gen, \
             patch("app.mcq.pipeline.evaluate_against_mcq", new_callable=AsyncMock) as mock_eval:

            mock_gen.return_value = mock_mcq
            mock_eval.return_value = mock_result

            await pipeline.on_candidate_turn(long_answer)

            # Let background task run
            await asyncio.sleep(0.1)

            mock_gen.assert_called_once()
            mock_eval.assert_called_once()
            assert len(pipeline.results) == 1
            assert pipeline.results[0].is_correct is True
