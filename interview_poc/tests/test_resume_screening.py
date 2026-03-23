"""
Tests for the resume screening endpoint.

Run with:
    pytest tests/test_resume_screening.py -v
"""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from datetime import datetime
from fastapi.testclient import TestClient

from app.main import app
from app.resume.models import ResumeScreeningResult, SkillMatch

client = TestClient(app)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_RESUME = """
Jane Doe
jane.doe@email.com | github.com/janedoe

EXPERIENCE
Senior ML Engineer — Acme AI (2021–Present)
- Designed and deployed RAG pipelines using LangChain and FAISS at scale
- Fine-tuned LLMs (LLaMA 2, Mistral) with LoRA on domain-specific datasets
- Built evaluation frameworks using RAGAS and custom metrics
- Led a team of 4 engineers; reduced latency by 40% via quantisation

ML Engineer — DataCo (2019–2021)
- Developed NLP models (BERT, RoBERTa) for text classification
- Managed MLflow experiment tracking and model versioning

EDUCATION
M.Sc. Computer Science — Stanford University (2019)
B.Eng. Software Engineering — MIT (2017)

SKILLS
Python, PyTorch, TensorFlow, LangChain, FAISS, Pinecone, AWS SageMaker,
Docker, Kubernetes, FastAPI, PostgreSQL, Redis
"""

SAMPLE_JD = """
Senior AI Engineer — LLM Platform

We are looking for a Senior AI Engineer to join our LLM Platform team.

Requirements:
- 4+ years of experience in ML/AI engineering
- Strong Python skills and familiarity with PyTorch or TensorFlow
- Experience building and deploying RAG (Retrieval-Augmented Generation) pipelines
- Knowledge of vector databases (Pinecone, Weaviate, FAISS)
- Experience with LLM fine-tuning techniques (LoRA, QLoRA)
- Familiarity with evaluation frameworks for LLMs
- Experience with cloud platforms (AWS, GCP, or Azure)
- Strong understanding of MLOps practices

Nice to have:
- Experience with LangChain or LlamaIndex
- Kubernetes / container orchestration
- Leadership or mentoring experience
"""

MOCK_RESULT = ResumeScreeningResult(
    screened_at=datetime.utcnow(),
    candidate_name="Jane Doe",
    job_title="Senior AI Engineer — LLM Platform",
    overall_fit_score=88,
    skills_score=92,
    experience_score=85,
    education_score=90,
    recommendation="Strong Fit",
    summary=(
        "Jane Doe is a strong match for the Senior AI Engineer role. "
        "She brings direct experience with RAG pipelines, LLM fine-tuning, and "
        "vector databases, meeting the core technical requirements. "
        "Her leadership background is a notable bonus."
    ),
    skill_matches=[
        SkillMatch(
            requirement="RAG pipeline experience",
            found_in_resume=True,
            evidence="Designed and deployed RAG pipelines using LangChain and FAISS",
            strength="strong"
        ),
        SkillMatch(
            requirement="LLM fine-tuning (LoRA/QLoRA)",
            found_in_resume=True,
            evidence="Fine-tuned LLMs (LLaMA 2, Mistral) with LoRA",
            strength="strong"
        ),
        SkillMatch(
            requirement="Vector databases",
            found_in_resume=True,
            evidence="FAISS, Pinecone listed in skills",
            strength="strong"
        ),
        SkillMatch(
            requirement="Kubernetes",
            found_in_resume=True,
            evidence="Kubernetes listed in skills",
            strength="partial"
        ),
    ],
    strengths=[
        "Direct RAG and LLM fine-tuning experience",
        "Proven leadership (team of 4)",
        "Strong educational background (Stanford MSc)",
    ],
    gaps=[
        "No explicit mention of QLoRA specifically",
        "GCP/Azure experience not mentioned",
    ],
    suggested_interview_topics=[
        "Deep dive on RAG evaluation methodology",
        "LoRA vs QLoRA trade-offs in their experience",
        "Approach to MLOps at scale",
    ]
)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@patch("app.resume.routes.screen_resume", new_callable=AsyncMock)
def test_screen_with_text_files(mock_screen):
    """Happy path: both resume and JD uploaded as plain text files."""
    mock_screen.return_value = MOCK_RESULT

    response = client.post(
        "/resume/screen",
        files={
            "resume": ("resume.txt", SAMPLE_RESUME.encode(), "text/plain"),
            "job_description": ("jd.txt", SAMPLE_JD.encode(), "text/plain"),
        }
    )

    assert response.status_code == 200
    data = response.json()
    assert data["overall_fit_score"] == 88
    assert data["recommendation"] == "Strong Fit"
    assert data["candidate_name"] == "Jane Doe"
    assert len(data["skill_matches"]) == 4
    mock_screen.assert_awaited_once()


@pytest.mark.asyncio
@patch("app.resume.routes.screen_resume", new_callable=AsyncMock)
def test_screen_with_jd_text_form_field(mock_screen):
    """JD provided as raw form text instead of a file."""
    mock_screen.return_value = MOCK_RESULT

    response = client.post(
        "/resume/screen",
        files={
            "resume": ("resume.txt", SAMPLE_RESUME.encode(), "text/plain"),
        },
        data={"job_description_text": SAMPLE_JD}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["recommendation"] == "Strong Fit"


def test_screen_missing_jd():
    """Should return 422 when neither JD file nor JD text is provided."""
    response = client.post(
        "/resume/screen",
        files={
            "resume": ("resume.txt", SAMPLE_RESUME.encode(), "text/plain"),
        }
    )
    assert response.status_code == 422
    assert "job_description" in response.json()["detail"].lower()


def test_screen_empty_resume():
    """Should return 422 when resume file is empty."""
    response = client.post(
        "/resume/screen",
        files={
            "resume": ("resume.txt", b"", "text/plain"),
            "job_description": ("jd.txt", SAMPLE_JD.encode(), "text/plain"),
        }
    )
    assert response.status_code == 422


def test_screen_too_short_resume():
    """Should return 422 when resume is too short to be meaningful."""
    response = client.post(
        "/resume/screen",
        files={
            "resume": ("resume.txt", b"John Doe", "text/plain"),
            "job_description": ("jd.txt", SAMPLE_JD.encode(), "text/plain"),
        }
    )
    assert response.status_code == 422
    assert "short" in response.json()["detail"].lower()


@pytest.mark.asyncio
@patch("app.resume.routes.screen_resume", new_callable=AsyncMock)
def test_screen_llm_failure(mock_screen):
    """Should return 500 when the LLM screener returns None."""
    mock_screen.return_value = None

    response = client.post(
        "/resume/screen",
        files={
            "resume": ("resume.txt", SAMPLE_RESUME.encode(), "text/plain"),
            "job_description": ("jd.txt", SAMPLE_JD.encode(), "text/plain"),
        }
    )
    assert response.status_code == 500
    assert "failed" in response.json()["detail"].lower()
