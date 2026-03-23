import json
import anthropic
from typing import Optional

from app.core.config import settings
from app.grading.models import (
    TranscriptGradingResult,
    OverallGrade, QuestionGrade,
    ScoreField, QuestionCounts, AnswerCorrectness,
)

client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

GRADING_PROMPT = """
You are an expert technical interviewer grading a completed interview transcript.
Analyse the full conversation below and produce a structured evaluation.

<transcript>
{transcript}
</transcript>

---
GRADING RUBRICS
---

### Per-question accuracy (ground_truth_per_question)
For every question the interviewer asked, assign an accuracy score:
  3 = Correct / strong answer — candidate demonstrated clear understanding
  2 = Partial — answer was on the right track but incomplete or contained errors
  1 = Incorrect / wrong — answer was wrong, off-topic, or the question was skipped

### Overall scores (ground_truth_overall)

technical_ability (1–5):
  5 = Exceptional depth and breadth across all topics
  4 = Solid technical knowledge with minor gaps
  3 = Adequate but inconsistent; some gaps in fundamentals
  2 = Significant gaps; struggled with core concepts
  1 = Very weak; could not answer most technical questions

confidence (1–5):
  5 = Highly confident and articulate throughout
  4 = Generally confident with occasional hesitation
  3 = Mixed — confident in some areas, uncertain in others
  2 = Often hesitant or unsure
  1 = Very low confidence; heavily uncertain throughout

relevance_of_answers (1–5):
  5 = Every answer was directly relevant and on-point
  4 = Mostly relevant with minor tangents
  3 = Some relevant answers, some wandering or off-topic
  2 = Frequently off-topic or missing the point of questions
  1 = Answers were largely irrelevant

role_fit (0–100):
  A holistic percentage of how well this candidate fits the role being
  interviewed for, based on the depth, relevance, and accuracy of their answers.

overall (1–5):
  Holistic score combining technical ability, communication, and role fit.

question_counts:
  Count how many questions the interviewer asked total, how many the candidate
  meaningfully answered (even partially), and how many were skipped/unanswered.

answer_correctness:
  Based on per-question accuracy: correct = accuracy 3, incorrect = accuracy 1,
  unanswered = skipped questions (accuracy 1 due to no answer given).
  Note: "unanswered" is a subset of "incorrect" in the counts — count them separately.

---

Respond ONLY with valid JSON in this exact format, no markdown, no preamble:
{{
  "ground_truth_overall": {{
    "technical_ability": {{"score": <1-5>}},
    "confidence": {{"score": <1-5>}},
    "relevance_of_answers": {{"score": <1-5>}},
    "role_fit": {{"score": <0-100>}},
    "overall": {{"score": <1-5>}},
    "question_counts": {{
      "total_asked": <int>,
      "answered": <int>,
      "unanswered": <int>
    }},
    "answer_correctness": {{
      "correct": <int>,
      "incorrect": <int>,
      "unanswered": <int>
    }}
  }},
  "ground_truth_per_question": [
    {{
      "question": "<the exact question asked>",
      "candidate_answer": "<summary of what candidate said, max 2 sentences>",
      "accuracy": <1|2|3>,
      "reasoning": "<one sentence justification for the accuracy score>"
    }}
  ]
}}

Important:
- Only include questions asked by the interviewer (role: assistant / Interviewer)
- Preserve the order questions were asked
- Do not invent questions that weren't asked
- answer_correctness.unanswered must equal question_counts.unanswered
- answer_correctness.correct + answer_correctness.incorrect + answer_correctness.unanswered
  must equal question_counts.total_asked
"""


async def grade_transcript(
    transcript_text: str,
    session_id: Optional[str] = None,
) -> Optional[TranscriptGradingResult]:
    """
    Send the full interview transcript to Claude and return a structured grade.
    Returns None if grading fails.
    """
    prompt = GRADING_PROMPT.format(transcript=transcript_text)

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=3000,
            messages=[{"role": "user", "content": prompt}]
        )

        raw = response.content[0].text.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)

        # --- Parse overall ---
        ov = data["ground_truth_overall"]
        overall = OverallGrade(
            technical_ability=ScoreField(**ov["technical_ability"]),
            confidence=ScoreField(**ov["confidence"]),
            relevance_of_answers=ScoreField(**ov["relevance_of_answers"]),
            role_fit=ScoreField(**ov["role_fit"]),
            overall=ScoreField(**ov["overall"]),
            question_counts=QuestionCounts(**ov["question_counts"]),
            answer_correctness=AnswerCorrectness(**ov["answer_correctness"]),
        )

        # --- Parse per-question ---
        per_question = [
            QuestionGrade(**q) for q in data["ground_truth_per_question"]
        ]

        return TranscriptGradingResult(
            session_id=session_id,
            ground_truth_overall=overall,
            ground_truth_per_question=per_question,
        )

    except Exception as e:
        print(f"[Transcript Grader] Grading failed: {e}")
        return None
