"""
Tests for the transcript grading endpoints.

Run with:
    pytest tests/test_transcript_grading.py -v
"""

import pytest
from unittest.mock import AsyncMock, patch
from datetime import datetime
from fastapi.testclient import TestClient

from app.main import app
from app.grading.models import (
    TranscriptGradingResult,
    OverallGrade, QuestionGrade,
    ScoreField, QuestionCounts, AnswerCorrectness,
)

client = TestClient(app)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

SAMPLE_TRANSCRIPT = """
Interviewer: Can you explain what RAG stands for and how it works at a high level?
Candidate: RAG stands for Retrieval Augmented Generation. The idea is that instead of relying solely on the LLM's parametric memory, you retrieve relevant documents from an external knowledge base at inference time and feed them as context to the model. This helps reduce hallucinations and keeps answers grounded in up-to-date information.

Interviewer: What are some common chunking strategies when building a RAG pipeline?
Candidate: You can do fixed-size chunking, sentence-based chunking, or semantic chunking. Fixed-size is simple but can split mid-sentence. Semantic chunking groups content by meaning using embeddings, which tends to produce better retrieval results.

Interviewer: How would you handle a situation where the retrieved context contradicts the LLM's training knowledge?
Candidate: I'd generally trust the retrieved context over the model's training data since it's more recent and task-specific. You can also add explicit instructions in the system prompt telling the model to prioritise retrieved content.

Interviewer: What embedding models have you worked with?
Candidate: I've used OpenAI's text-embedding-ada-002, as well as open-source models like BGE and E5. For production I usually benchmark a few options on domain-specific data.

Interviewer: Can you explain the difference between dense and sparse retrieval?
Candidate: Dense retrieval uses learned embeddings and cosine similarity — models like DPR or bi-encoders. Sparse retrieval is keyword-based like BM25. Hybrid approaches combine both for better coverage.
"""

MOCK_RESULT = TranscriptGradingResult(
    session_id=None,
    graded_at=datetime.utcnow(),
    ground_truth_overall=OverallGrade(
        technical_ability=ScoreField(score=4),
        confidence=ScoreField(score=4),
        relevance_of_answers=ScoreField(score=5),
        role_fit=ScoreField(score=78),
        overall=ScoreField(score=4),
        question_counts=QuestionCounts(total_asked=5, answered=5, unanswered=0),
        answer_correctness=AnswerCorrectness(correct=4, incorrect=1, unanswered=0),
    ),
    ground_truth_per_question=[
        QuestionGrade(
            question="Can you explain what RAG stands for and how it works at a high level?",
            candidate_answer="Correctly explained RAG as Retrieval Augmented Generation with retrieval from external KB.",
            accuracy=3,
            reasoning="Complete and accurate explanation covering the core mechanism."
        ),
        QuestionGrade(
            question="What are some common chunking strategies when building a RAG pipeline?",
            candidate_answer="Covered fixed-size, sentence-based, and semantic chunking.",
            accuracy=3,
            reasoning="Named three valid strategies and explained the trade-offs."
        ),
        QuestionGrade(
            question="How would you handle a situation where the retrieved context contradicts the LLM's training knowledge?",
            candidate_answer="Prioritise retrieved context; add system prompt instructions.",
            accuracy=3,
            reasoning="Practical and correct approach."
        ),
        QuestionGrade(
            question="What embedding models have you worked with?",
            candidate_answer="Mentioned ada-002, BGE and E5; benchmarks on domain data.",
            accuracy=3,
            reasoning="Specific examples with good production awareness."
        ),
        QuestionGrade(
            question="Can you explain the difference between dense and sparse retrieval?",
            candidate_answer="Dense = embeddings/cosine, sparse = BM25; mentioned hybrid.",
            accuracy=2,
            reasoning="Correct overview but missed re-ranking nuances."
        ),
    ]
)


# ---------------------------------------------------------------------------
# Tests — POST /interview/grade (raw transcript)
# ---------------------------------------------------------------------------

@patch("app.grading.routes.grade_transcript", new_callable=AsyncMock)
def test_grade_raw_transcript_text(mock_grade):
    """Happy path: grade via form text field."""
    mock_grade.return_value = MOCK_RESULT

    response = client.post(
        "/interview/grade",
        data={"transcript_text": SAMPLE_TRANSCRIPT}
    )

    assert response.status_code == 200
    data = response.json()

    overall = data["ground_truth_overall"]
    assert overall["technical_ability"]["score"] == 4
    assert overall["confidence"]["score"] == 4
    assert overall["role_fit"]["score"] == 78
    assert overall["question_counts"]["total_asked"] == 5
    assert overall["answer_correctness"]["correct"] == 4
    assert overall["answer_correctness"]["unanswered"] == 0

    per_q = data["ground_truth_per_question"]
    assert len(per_q) == 5
    assert all("accuracy" in q for q in per_q)
    assert all("reasoning" in q for q in per_q)

    mock_grade.assert_awaited_once()


@patch("app.grading.routes.grade_transcript", new_callable=AsyncMock)
def test_grade_raw_transcript_file(mock_grade):
    """Happy path: grade via uploaded .txt file."""
    mock_grade.return_value = MOCK_RESULT

    response = client.post(
        "/interview/grade",
        files={"transcript_file": ("transcript.txt", SAMPLE_TRANSCRIPT.encode(), "text/plain")}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["ground_truth_overall"]["overall"]["score"] == 4


@patch("app.grading.routes.grade_transcript", new_callable=AsyncMock)
def test_grade_with_optional_session_id(mock_grade):
    """session_id passed in form is echoed back in the result."""
    result_with_id = MOCK_RESULT.model_copy(update={"session_id": "test-session-42"})
    mock_grade.return_value = result_with_id

    response = client.post(
        "/interview/grade",
        data={"transcript_text": SAMPLE_TRANSCRIPT, "session_id": "test-session-42"}
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == "test-session-42"


def test_grade_missing_transcript():
    """Should 422 when neither text nor file is provided."""
    response = client.post("/interview/grade", data={})
    assert response.status_code == 422
    assert "transcript_text" in response.json()["detail"].lower() or \
           "provide" in response.json()["detail"].lower()


def test_grade_empty_file():
    """Should 422 when uploaded file is empty."""
    response = client.post(
        "/interview/grade",
        files={"transcript_file": ("t.txt", b"", "text/plain")}
    )
    assert response.status_code == 422


def test_grade_too_short_transcript():
    """Should 422 when transcript is too short to grade."""
    response = client.post(
        "/interview/grade",
        data={"transcript_text": "Interviewer: Hi\nCandidate: Hi"}
    )
    assert response.status_code == 422
    assert "short" in response.json()["detail"].lower()


@patch("app.grading.routes.grade_transcript", new_callable=AsyncMock)
def test_grade_llm_failure(mock_grade):
    """Should 500 when LLM grader returns None."""
    mock_grade.return_value = None

    response = client.post(
        "/interview/grade",
        data={"transcript_text": SAMPLE_TRANSCRIPT}
    )
    assert response.status_code == 500


# ---------------------------------------------------------------------------
# Tests — POST /interview/session/{session_id}/grade
# ---------------------------------------------------------------------------

@patch("app.grading.routes.grade_transcript", new_callable=AsyncMock)
def test_grade_by_session_id(mock_grade):
    """Happy path: grade a session that exists in the session store."""
    from app.core.session_store import session_store
    from app.core.models import SessionTranscript, TranscriptTurn

    # Seed a fake session
    sid = "grade-test-session"
    transcript = SessionTranscript(session_id=sid)
    for role, content in [
        ("assistant", "What is attention in transformers?"),
        ("user", "Attention lets each token attend to all others via Q, K, V matrices."),
        ("assistant", "How does multi-head attention differ from single-head?"),
        ("user", "Multi-head runs attention in parallel across subspaces for richer representations."),
    ]:
        transcript.add_turn(role, content)
    session_store._transcripts[sid] = transcript

    mock_grade.return_value = MOCK_RESULT

    response = client.post(f"/interview/session/{sid}/grade")
    assert response.status_code == 200
    assert "ground_truth_overall" in response.json()


def test_grade_session_not_found():
    """Should 404 for a non-existent session."""
    response = client.post("/interview/session/nonexistent-xyz/grade")
    assert response.status_code == 404


def test_grade_empty_session():
    """Should 422 for a session with no transcript turns."""
    from app.core.session_store import session_store
    from app.core.models import SessionTranscript

    sid = "empty-session-grade"
    session_store._transcripts[sid] = SessionTranscript(session_id=sid)

    response = client.post(f"/interview/session/{sid}/grade")
    assert response.status_code == 422
    assert "empty" in response.json()["detail"].lower()


# ---------------------------------------------------------------------------
# Schema integrity test
# ---------------------------------------------------------------------------

@patch("app.grading.routes.grade_transcript", new_callable=AsyncMock)
def test_schema_counts_are_consistent(mock_grade):
    """answer_correctness totals must equal total_asked."""
    mock_grade.return_value = MOCK_RESULT

    response = client.post(
        "/interview/grade",
        data={"transcript_text": SAMPLE_TRANSCRIPT}
    )
    data = response.json()
    ac = data["ground_truth_overall"]["answer_correctness"]
    qc = data["ground_truth_overall"]["question_counts"]

    assert ac["correct"] + ac["incorrect"] + ac["unanswered"] == qc["total_asked"]
    assert ac["unanswered"] == qc["unanswered"]
