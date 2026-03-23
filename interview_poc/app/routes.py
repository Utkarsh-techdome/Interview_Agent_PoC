import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import JSONResponse

from app.core.session_store import session_store
from app.core.models import SessionEvaluation
from app.agent.session import DeepgramAgentSession
from app.mcq.pipeline import MCQPipeline

router = APIRouter(prefix="/interview", tags=["interview"])

# Active sessions: session_id -> (DeepgramAgentSession, MCQPipeline)
_active_sessions: dict = {}


@router.post("/session/start")
async def start_session():
    """
    Create a new interview session.
    Returns session_id to be used when connecting via WebSocket.
    """
    session_id = session_store.create_session()
    return {"session_id": session_id, "status": "created"}


@router.websocket("/session/{session_id}/stream")
async def stream_audio(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint for the telephony bridge.

    Flow:
    1. Telephony client connects here
    2. We open a Deepgram Agent session on their behalf
    3. Audio from caller → forwarded to Deepgram
    4. Audio from Deepgram agent → forwarded back to caller
    5. ConversationText events → transcript + MCQ pipeline
    """
    transcript = session_store.get_transcript(session_id)
    if not transcript:
        await websocket.close(code=4004, reason="Session not found")
        return

    await websocket.accept()
    print(f"[{session_id}] Telephony client connected.")

    mcq_pipeline = MCQPipeline(session_id=session_id)

    async def on_transcript_turn(role: str, content: str):
        """Callback fired on every ConversationText event from Deepgram."""
        if role == "assistant":
            mcq_pipeline.on_agent_turn(content)
        elif role == "user":
            await mcq_pipeline.on_candidate_turn(content)

    async def on_agent_audio(audio_bytes: bytes):
        """Forward agent TTS audio back to telephony client."""
        try:
            await websocket.send_bytes(audio_bytes)
        except Exception:
            pass

    dg_session = DeepgramAgentSession(
        session_id=session_id,
        on_transcript_turn=on_transcript_turn,
        on_agent_audio=on_agent_audio,
    )

    _active_sessions[session_id] = (dg_session, mcq_pipeline)

    try:
        await dg_session.connect()

        # Spin up background tasks
        keepalive_task = asyncio.create_task(dg_session.run_keepalive_loop())
        listen_task = asyncio.create_task(dg_session.listen())

        # Forward incoming audio from telephony → Deepgram
        async for message in websocket.iter_bytes():
            await dg_session.send_audio(message)

    except WebSocketDisconnect:
        print(f"[{session_id}] Telephony client disconnected.")

    finally:
        keepalive_task.cancel()
        listen_task.cancel()
        await dg_session.disconnect()

        # Build and store final evaluation
        transcript = session_store.get_transcript(session_id)
        if transcript:
            evaluation = mcq_pipeline.build_evaluation(transcript)
            session_store.save_evaluation(evaluation)
            print(
                f"[{session_id}] Session ended. "
                f"Score: {evaluation.total_score}/{evaluation.max_score} "
                f"({evaluation.percentage}%)"
            )

        _active_sessions.pop(session_id, None)


@router.get("/session/{session_id}/transcript")
async def get_transcript(session_id: str):
    """Return the live or completed transcript for a session."""
    transcript = session_store.get_transcript(session_id)
    if not transcript:
        raise HTTPException(status_code=404, detail="Session not found")
    return transcript


@router.get("/session/{session_id}/evaluation")
async def get_evaluation(session_id: str):
    """Return the final MCQ evaluation for a completed session."""
    evaluation = session_store.get_evaluation(session_id)
    if not evaluation:
        raise HTTPException(
            status_code=404,
            detail="Evaluation not ready — session may still be active"
        )
    return evaluation


@router.get("/sessions")
async def list_sessions():
    """List all known session IDs."""
    return {"sessions": session_store.list_sessions()}
