import json
import anthropic
from typing import Optional

from app.core.config import settings
from app.resume.models import ResumeScreeningResult, SkillMatch

client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

SCREENING_PROMPT = """
You are an expert technical recruiter and hiring manager. Your task is to evaluate how well a candidate's resume matches a given job description, and produce a structured fit assessment.

<job_description>
{job_description}
</job_description>

<resume>
{resume_text}
</resume>

Analyze the resume against the job description across these dimensions:
1. **Skills match** — required/preferred technical and soft skills present vs missing
2. **Experience match** — years of experience, domain relevance, seniority level
3. **Education match** — degree requirements, certifications, field of study

Then produce an overall fit assessment.

Respond ONLY with valid JSON in this exact format, no markdown, no preamble:
{{
  "candidate_name": "<full name extracted from resume, or null if not found>",
  "job_title": "<job title from JD, or null>",
  "overall_fit_score": <0-100 integer>,
  "skills_score": <0-100 integer>,
  "experience_score": <0-100 integer>,
  "education_score": <0-100 integer>,
  "recommendation": "<one of: Strong Fit | Potential Fit | Weak Fit | Not a Fit>",
  "summary": "<2-3 sentence plain-English verdict explaining the score>",
  "skill_matches": [
    {{
      "requirement": "<skill or requirement from JD>",
      "found_in_resume": <true|false>,
      "evidence": "<brief quote or phrase from resume, or null>",
      "strength": "<strong|partial|missing>"
    }}
  ],
  "strengths": ["<key strength 1>", "<key strength 2>", ...],
  "gaps": ["<gap 1>", "<gap 2>", ...],
  "suggested_interview_topics": ["<topic 1>", "<topic 2>", "<topic 3>"]
}}

Guidelines:
- Extract 5-10 of the most important requirements from the JD for skill_matches
- Be objective and evidence-based; cite specific resume content for evidence
- strengths and gaps should each have 3-5 items
- suggested_interview_topics should probe the most important gaps or verify key claims
- Score calibration: 80-100 = Strong Fit, 60-79 = Potential Fit, 40-59 = Weak Fit, <40 = Not a Fit
"""


async def screen_resume(
    resume_text: str,
    job_description: str,
) -> Optional[ResumeScreeningResult]:
    """
    Use Claude to score a resume against a job description.
    Returns a structured ResumeScreeningResult, or None on failure.
    """
    prompt = SCREENING_PROMPT.format(
        job_description=job_description,
        resume_text=resume_text,
    )

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}]
        )

        raw = response.content[0].text.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)

        skill_matches = [SkillMatch(**sm) for sm in data.pop("skill_matches", [])]

        return ResumeScreeningResult(
            **data,
            skill_matches=skill_matches,
        )

    except Exception as e:
        print(f"[Resume Screener] Screening failed: {e}")
        return None
