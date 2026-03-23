# AI Interview PoC

Deepgram Voice Agent interview system with silent MCQ rubric evaluation.

## Architecture

```
Telephony Client (caller)
        |
        | WebSocket (audio bytes)
        |
FastAPI /interview/session/{id}/stream
        |
        |---> DeepgramAgentSession
        |         |
        |         |--- Sends Settings on connect
        |         |--- Forwards caller audio to Deepgram
        |         |--- Receives ConversationText events → transcript
        |         |--- Receives agent TTS audio → forwards back to caller
        |
        |---> MCQPipeline (background, never blocks conversation)
                  |
                  |--- on_candidate_turn()
                            |
                            |---> MCQ Generator (Claude) → MCQQuestion
                            |---> MCQ Evaluator (Claude) → MCQRubricResult
                            |---> Appended to session results
```

## Project Structure

```
interview_poc/
├── app/
│   ├── main.py              # FastAPI entrypoint
│   ├── routes.py            # All HTTP + WebSocket endpoints
│   ├── core/
│   │   ├── config.py        # Settings from env vars
│   │   ├── models.py        # Pydantic models (transcript, MCQ, evaluation)
│   │   └── session_store.py # In-memory session state
│   ├── agent/
│   │   ├── session.py       # Deepgram WebSocket session handler
│   │   └── settings.py      # Deepgram Settings message builder
│   └── mcq/
│       ├── generator.py     # Claude → generates MCQ from candidate answer
│       ├── evaluator.py     # Claude → scores candidate answer vs MCQ
│       └── pipeline.py      # Orchestrates generator + evaluator per turn
├── tests/
│   └── test_mcq_pipeline.py
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

### 1. Clone and install dependencies

```bash
cd interview_poc
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in your keys:
# DEEPGRAM_API_KEY=...
# ANTHROPIC_API_KEY=...
```

### 3. Run the server

```bash
uvicorn app.main:app --reload --port 8000
```

---

## API Reference

### POST /interview/session/start
Creates a new interview session.

**Response:**
```json
{
  "session_id": "uuid-string",
  "status": "created"
}
```

---

### WS /interview/session/{session_id}/stream
WebSocket endpoint for the telephony bridge.

- Connect here from your telephony app
- Send raw audio bytes (linear16, 16kHz) as binary frames
- Receive agent TTS audio back as binary frames
- Transcript and MCQ evaluation happen automatically in the background

---

### GET /interview/session/{session_id}/transcript
Returns the live or completed conversation transcript.

**Response:**
```json
{
  "session_id": "...",
  "turns": [
    {"role": "assistant", "content": "Hello, let's begin..."},
    {"role": "user", "content": "I worked on a multi-agent system..."}
  ],
  "started_at": "...",
  "ended_at": "..."
}
```

---

### GET /interview/session/{session_id}/evaluation
Returns the final MCQ rubric evaluation (available after session ends).

**Response:**
```json
{
  "session_id": "...",
  "total_score": 3.0,
  "max_score": 5.0,
  "percentage": 60.0,
  "mcq_results": [
    {
      "mcq": {
        "question": "What is the purpose of a BigQuery dry run?",
        "topic": "syntactic validation",
        "correct_label": "B",
        "options": [...]
      },
      "candidate_answer_text": "I used dry run to check if the query would execute...",
      "matched_option": "B",
      "is_correct": true,
      "score": 1.0,
      "reasoning": "Candidate correctly identified syntactic validation as the purpose."
    }
  ]
}
```

---

## How MCQ Rubric Works

1. Candidate answers a question over the phone (voice)
2. Deepgram STT converts speech → text → `ConversationText` event
3. MCQ Pipeline receives the candidate's text turn
4. **In the background**, Claude generates a targeted MCQ based on the answer
5. Claude then evaluates whether the candidate's answer maps to the correct option
6. Result is stored silently — candidate never knows this is happening
7. After the call ends, full evaluation is available via the `/evaluation` endpoint

The candidate only ever experiences a natural phone interview.
The MCQ layer is entirely invisible to them.

---

## Telephony Integration Notes

Your telephony app (Twilio, Vonage, etc.) needs to:
1. Call `POST /interview/session/start` to get a `session_id`
2. Connect to `WS /interview/session/{session_id}/stream`
3. Stream caller audio as binary WebSocket frames (linear16, 16kHz)
4. Play back binary frames it receives (agent TTS audio)

That's it. Everything else is handled internally.
