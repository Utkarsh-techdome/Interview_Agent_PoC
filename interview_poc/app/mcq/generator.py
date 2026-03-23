import json
import anthropic
from typing import Optional

from app.core.config import settings
from app.core.models import MCQQuestion, MCQOption

client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

MCQ_GENERATION_PROMPT = """
You are an expert technical interviewer evaluating an AI Engineer candidate.

The candidate just said the following in a job interview:
<candidate_answer>
{candidate_answer}
</candidate_answer>

The broader interview topic being discussed was:
<topic_context>
{topic_context}
</topic_context>

Your task: Generate ONE high-quality multiple choice question that tests the core 
technical concept the candidate was discussing. This MCQ will be used as a silent 
backend rubric to evaluate whether the candidate's answer was correct.

Rules for the MCQ:
- The correct answer must map directly to what a correct answer to this topic looks like
- Distractors (wrong options) must be plausible — not obviously wrong
- Difficulty should be appropriate for a senior AI Engineer role
- The question must be specific, not generic

Respond ONLY with valid JSON in this exact format, no markdown, no preamble:
{{
  "question": "<the MCQ question>",
  "topic": "<2-4 word topic label>",
  "options": [
    {{"label": "A", "text": "<option text>", "is_correct": false}},
    {{"label": "B", "text": "<option text>", "is_correct": true}},
    {{"label": "C", "text": "<option text>", "is_correct": false}},
    {{"label": "D", "text": "<option text>", "is_correct": false}}
  ],
  "correct_label": "<A|B|C|D>"
}}
"""


async def generate_mcq(
    candidate_answer: str,
    topic_context: str,
    turn_index: int
) -> Optional[MCQQuestion]:
    """
    Given a candidate's answer text, silently generate an MCQ rubric question.
    Returns None if generation fails.
    """
    prompt = MCQ_GENERATION_PROMPT.format(
        candidate_answer=candidate_answer,
        topic_context=topic_context
    )

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}]
        )

        raw = response.content[0].text.strip()
        # Strip accidental markdown fences
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)

        options = [MCQOption(**opt) for opt in data["options"]]

        return MCQQuestion(
            question=data["question"],
            topic=data["topic"],
            options=options,
            correct_label=data["correct_label"],
            generated_from_turn=turn_index
        )

    except Exception as e:
        print(f"[MCQ Generator] Failed to generate MCQ: {e}")
        return None
