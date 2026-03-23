import json
import anthropic
from typing import Optional

from app.core.config import settings
from app.core.models import MCQQuestion, MCQRubricResult

client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

EVALUATION_PROMPT = """
You are evaluating a technical interview candidate's answer against a rubric.

The rubric question is:
<question>{question}</question>

The correct answer is: {correct_label}) {correct_text}

The candidate said:
<candidate_answer>{candidate_answer}</candidate_answer>

Task:
1. Determine which option (A/B/C/D) best matches what the candidate said
2. Determine if that maps to the correct answer
3. Provide brief reasoning (1-2 sentences)

Respond ONLY with valid JSON, no markdown:
{{
  "matched_option": "<A|B|C|D or null if no match>",
  "is_correct": <true|false>,
  "reasoning": "<brief explanation>"
}}
"""


async def evaluate_against_mcq(
    session_id: str,
    mcq: MCQQuestion,
    candidate_answer: str
) -> MCQRubricResult:
    """
    Maps a candidate's open-ended answer against the MCQ rubric.
    Returns a scored MCQRubricResult.
    """
    correct_option = next(
        (o for o in mcq.options if o.label == mcq.correct_label), None
    )
    correct_text = correct_option.text if correct_option else ""

    options_text = "\n".join(
        f"{o.label}) {o.text}" for o in mcq.options
    )

    prompt = EVALUATION_PROMPT.format(
        question=mcq.question,
        correct_label=mcq.correct_label,
        correct_text=correct_text,
        candidate_answer=candidate_answer
    )

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}]
        )

        raw = response.content[0].text.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)

        return MCQRubricResult(
            session_id=session_id,
            mcq=mcq,
            candidate_answer_text=candidate_answer,
            matched_option=data.get("matched_option"),
            is_correct=data.get("is_correct", False),
            score=1.0 if data.get("is_correct") else 0.0,
            reasoning=data.get("reasoning", "")
        )

    except Exception as e:
        print(f"[MCQ Evaluator] Evaluation failed: {e}")
        # Return a failed result rather than crashing
        return MCQRubricResult(
            session_id=session_id,
            mcq=mcq,
            candidate_answer_text=candidate_answer,
            matched_option=None,
            is_correct=False,
            score=0.0,
            reasoning=f"Evaluation error: {str(e)}"
        )
