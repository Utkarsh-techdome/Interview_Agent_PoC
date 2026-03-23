import asyncio
import json
import websockets
from typing import Callable, Optional

from app.core.config import settings
from app.core.models import SessionTranscript
from app.core.session_store import session_store
from app.agent.settings import build_agent_settings


class DeepgramAgentSession:
    """
    Manages a single Deepgram Voice Agent WebSocket session.

    Responsibilities:
    - Connect to Deepgram Agent WebSocket
    - Send Settings message on connect
    - Relay audio chunks from telephony client to Deepgram
    - Relay audio chunks from Deepgram back to telephony client
    - Capture ConversationText events to build transcript
    - Emit transcript turns via callback so MCQ layer can react
    """

    def __init__(
        self,
        session_id: str,
        on_transcript_turn: Optional[Callable] = None,
        on_agent_audio: Optional[Callable] = None,
    ):
        self.session_id = session_id
        self.on_transcript_turn = on_transcript_turn  # async callback(role, content)
        self.on_agent_audio = on_agent_audio          # async callback(audio_bytes)
        self._ws = None
        self._running = False

    async def connect(self):
        """Open WebSocket connection to Deepgram and send Settings."""
        headers = {"Authorization": f"Token {settings.DEEPGRAM_API_KEY}"}
        self._ws = await websockets.connect(
            settings.DEEPGRAM_AGENT_URL,
            additional_headers=headers
        )
        self._running = True

        # Send Settings as the very first message
        await self._ws.send(json.dumps(build_agent_settings()))
        print(f"[{self.session_id}] Connected to Deepgram, Settings sent.")

    async def send_audio(self, audio_bytes: bytes):
        """Forward raw audio bytes from the caller to Deepgram."""
        if self._ws and self._running:
            await self._ws.send(audio_bytes)

    async def send_keepalive(self):
        """Send keep-alive to prevent WebSocket timeout."""
        if self._ws and self._running:
            await self._ws.send(json.dumps({"type": "KeepAlive"}))

    async def listen(self):
        """
        Main receive loop.
        Handles all server events from Deepgram:
          - ConversationText  → transcript + callback
          - binary frames     → agent audio → callback
          - errors/warnings   → log
        """
        async for message in self._ws:
            if isinstance(message, bytes):
                # Raw audio from agent TTS — forward to telephony
                if self.on_agent_audio:
                    await self.on_agent_audio(message)
                continue

            try:
                event = json.loads(message)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type", "")

            if event_type == "ConversationText":
                await self._handle_conversation_text(event)

            elif event_type == "Welcome":
                print(f"[{self.session_id}] Deepgram welcomed. Session ready.")

            elif event_type == "SettingsApplied":
                print(f"[{self.session_id}] Settings applied by Deepgram.")

            elif event_type == "AgentAudioDone":
                print(f"[{self.session_id}] Agent finished speaking turn.")

            elif event_type in ("Error", "Warning"):
                print(f"[{self.session_id}] {event_type}: {event}")

    async def _handle_conversation_text(self, event: dict):
        """
        ConversationText payload:
        {
            "type": "ConversationText",
            "role": "user" | "assistant",
            "content": "<spoken text>"
        }
        """
        role = event.get("role", "")
        content = event.get("content", "").strip()

        if not content:
            return

        # Persist to session transcript
        transcript = session_store.get_transcript(self.session_id)
        if transcript:
            transcript.add_turn(role=role, content=content)

        print(f"[{self.session_id}] [{role.upper()}]: {content}")

        # Notify listener (MCQ layer hooks in here)
        if self.on_transcript_turn:
            await self.on_transcript_turn(role=role, content=content)

    async def disconnect(self):
        """Cleanly close the WebSocket."""
        self._running = False
        if self._ws:
            await self._ws.close()
            print(f"[{self.session_id}] Disconnected from Deepgram.")
        session_store.end_session(self.session_id)

    async def run_keepalive_loop(self, interval: int = 5):
        """Background task — sends KeepAlive every `interval` seconds."""
        while self._running:
            await asyncio.sleep(interval)
            await self.send_keepalive()
