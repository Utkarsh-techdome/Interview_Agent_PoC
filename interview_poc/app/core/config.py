import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    DEEPGRAM_API_KEY: str = os.getenv("DEEPGRAM_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    INTERVIEW_QUESTIONS_COUNT: int = int(os.getenv("INTERVIEW_QUESTIONS_COUNT", "5"))
    AGENT_VOICE: str = os.getenv("AGENT_VOICE", "aura-2-theia-en")

    # Deepgram WebSocket endpoint
    DEEPGRAM_AGENT_URL: str = "wss://agent.deepgram.com/agent"


settings = Settings()
