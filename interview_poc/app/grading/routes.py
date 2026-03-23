from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from typing import Optional

from app.core.session_store import session_store
from app.grading.grader import grade_transcript

router = APIRouter(prefix="/interview", tags=["grading"])


@router.post(
    "/session/{session_id}/grade",
    summary="Grade an interview transcript by session ID"
)
async def grade_session(session_id: str):
    """
    Grade the transcript stored for an existing session.

    Looks up the session's transcript from the in-memory store,
    sends it to Claude for evaluation, and returns a structured grade
    matching the `ground_truth_overall` / `ground_truth_per_question` schema.

    **Errors:**
    - `404` — session not found
    - `422` — session has no transcript turns yet
    - `500` — LLM grading call failed
    """
    transcript = session_store.get_transcript(session_id)
    if not transcript:
        raise HTTPException(status_code=404, detail="Session not found.")

    if not transcript.turns:
        raise HTTPException(
            status_code=422,
            detail="Session transcript is empty — nothing to grade."
        )

    transcript_text = transcript.get_full_text()
    result = await grade_transcript(transcript_text, session_id=session_id)

    if result is None:
        raise HTTPException(
            status_code=500,
            detail="Grading failed. Please try again."
        )

    return result


@router.post(
    "/grade",
    summary="Grade a transcript submitted directly as text or file"
)
async def grade_raw_transcript(
    transcript_text: Optional[str] = Form(
        None,
        description="Raw interview transcript text. "
                    "Provide this OR upload a transcript_file."
    ),
    transcript_file: Optional[UploadFile] = File(
        None,
        description="Plain-text (.txt) transcript file. "
                    "Provide this OR supply transcript_text."
    ),
    session_id: Optional[str] = Form(
        None,
        description="Optional — attach a session ID to the result for traceability."
    ),
):
    """
    Grade any interview transcript without needing an active session.

    Useful for:
    - Offline / batch grading of stored transcripts
    - Grading transcripts from external systems
    - Testing and evaluation pipelines

    **Transcript format expected** (plain text):
    ```
    Interviewer: Tell me about your experience with RAG pipelines.
    Candidate: I've built several RAG systems using LangChain and FAISS...
    Interviewer: How do you handle hallucinations?
    Candidate: ...
    ```

    **Returns** a `TranscriptGradingResult` with:
    - `ground_truth_overall` — technical_ability, confidence, relevance_of_answers,
      role_fit, overall, question_counts, answer_correctness
    - `ground_truth_per_question` — per-question accuracy (1–3) with reasoning
    """
    # --- Resolve transcript text ---
    if transcript_file is not None:
        raw_bytes = await transcript_file.read()
        if not raw_bytes:
            raise HTTPException(
                status_code=422, detail="Uploaded transcript file is empty."
            )
        try:
            text = raw_bytes.decode("utf-8").strip()
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=422,
                detail="Could not decode transcript file. Please upload a UTF-8 text file."
            )
    elif transcript_text:
        text = transcript_text.strip()
    else:
        raise HTTPException(
            status_code=422,
            detail="Provide either 'transcript_text' or 'transcript_file'."
        )

    if len(text) < 100:
        raise HTTPException(
            status_code=422,
            detail="Transcript is too short to grade meaningfully."
        )

    result = await grade_transcript(text, session_id=session_id)

    if result is None:
        raise HTTPException(
            status_code=500,
            detail="Grading failed. Please try again."
        )

    return result
