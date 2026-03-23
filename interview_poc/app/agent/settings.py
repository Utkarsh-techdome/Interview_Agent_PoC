from app.core.config import settings

INTERVIEWER_SYSTEM_PROMPT = """
You are a professional AI Engineer interviewer. Your job is to conduct a structured 
technical interview with the candidate.

Guidelines:
- Ask exactly {question_count} technical questions, one at a time
- Wait for the candidate to finish answering before asking the next question
- Ask follow-up questions if the candidate's answer is vague or incomplete
- Focus on: LLMs, agentic systems, RAG, MLOps, system design, debugging
- Be professional but conversational
- After all questions are done, thank the candidate and end the interview

Start by introducing yourself briefly and asking the first question.
"""


def build_agent_settings(question_count: int = None) -> dict:
    """
    Returns the Deepgram Settings message payload.
    Sent as first message over WebSocket after connection.
    """
    count = question_count or settings.INTERVIEW_QUESTIONS_COUNT

    return {
        "type": "Settings",
        "audio": {
            "input": {
                "encoding": "linear16",
                "sample_rate": 16000
            },
            "output": {
                "encoding": "linear16",
                "sample_rate": 16000,
                "container": "none"
            }
        },
        "agent": {
            "listen": {
                "provider": {
                    "type": "deepgram",
                    "model": "nova-3",
                    "language": "en"
                }
            },
            "think": {
                "provider": {
                    "type": "open_ai",
                    "model": "gpt-4o-mini"
                },
                "prompt": INTERVIEWER_SYSTEM_PROMPT.format(
                    question_count=count
                )
            },
            "speak": {
                "provider": {
                    "type": "deepgram",
                    "model": settings.AGENT_VOICE
                }
            }
        }
    }
