import io
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from typing import Optional

from app.resume.screener import screen_resume

router = APIRouter(prefix="/resume", tags=["resume"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_text_from_upload(content: bytes, filename: str) -> str:
    """
    Extract plain text from an uploaded file.
    Supports: .txt, .pdf, .docx
    Falls back to raw UTF-8 decode for unknown types.
    """
    name = filename.lower()

    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(content))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages).strip()
        except Exception as e:
            raise HTTPException(
                status_code=422,
                detail=f"Could not extract text from PDF '{filename}': {e}"
            )

    if name.endswith(".docx"):
        try:
            import docx
            doc = docx.Document(io.BytesIO(content))
            return "\n".join(p.text for p in doc.paragraphs).strip()
        except Exception as e:
            raise HTTPException(
                status_code=422,
                detail=f"Could not extract text from DOCX '{filename}': {e}"
            )

    # Plain text / markdown / unknown — attempt UTF-8
    try:
        return content.decode("utf-8").strip()
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=422,
            detail=f"File '{filename}' is not a recognised format (pdf, docx, txt)."
        )


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@router.post("/screen", summary="Screen a resume against a job description")
async def screen_resume_endpoint(
    resume: UploadFile = File(..., description="Resume file (PDF, DOCX, or TXT)"),
    job_description: UploadFile = File(
        None, description="Job description file (PDF, DOCX, or TXT). "
                          "Provide either this OR job_description_text."
    ),
    job_description_text: Optional[str] = Form(
        None, description="Raw job description text. "
                          "Provide either this OR the job_description file."
    ),
):
    """
    Screen a resume against a job description and return an AI-powered fit score.

    **Inputs** (multipart/form-data):
    - `resume` — PDF, DOCX, or TXT file containing the candidate's resume
    - `job_description` — PDF, DOCX, or TXT file **or**
    - `job_description_text` — raw text pasted directly

    **Returns** a `ResumeScreeningResult` with:
    - `overall_fit_score` (0–100) and sub-scores (skills, experience, education)
    - `recommendation` — Strong Fit / Potential Fit / Weak Fit / Not a Fit
    - `skill_matches` — per-requirement breakdown with evidence
    - `strengths`, `gaps`, and `suggested_interview_topics`
    """

    # Validate: need at least one JD source
    if job_description is None and not job_description_text:
        raise HTTPException(
            status_code=422,
            detail="Provide either a 'job_description' file or 'job_description_text'."
        )

    # --- Extract resume text ---
    resume_bytes = await resume.read()
    if not resume_bytes:
        raise HTTPException(status_code=422, detail="Uploaded resume file is empty.")
    resume_text = _extract_text_from_upload(resume_bytes, resume.filename or "resume.txt")

    if len(resume_text) < 50:
        raise HTTPException(
            status_code=422,
            detail="Resume appears too short or could not be parsed. "
                   "Please check the file and try again."
        )

    # --- Extract JD text ---
    if job_description is not None:
        jd_bytes = await job_description.read()
        if not jd_bytes:
            raise HTTPException(status_code=422, detail="Uploaded JD file is empty.")
        jd_text = _extract_text_from_upload(jd_bytes, job_description.filename or "jd.txt")
    else:
        jd_text = job_description_text.strip()

    if len(jd_text) < 30:
        raise HTTPException(
            status_code=422,
            detail="Job description appears too short. Please provide more detail."
        )

    # --- Run screening ---
    result = await screen_resume(
        resume_text=resume_text,
        job_description=jd_text,
    )

    if result is None:
        raise HTTPException(
            status_code=500,
            detail="Resume screening failed. Please try again."
        )

    return result
