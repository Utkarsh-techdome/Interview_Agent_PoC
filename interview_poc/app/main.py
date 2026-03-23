from fastapi import FastAPI
from app.routes import router
from app.resume.routes import router as resume_router
from app.grading.routes import router as grading_router

app = FastAPI(
    title="AI Interview PoC",
    description="Deepgram Voice Agent interview with silent MCQ rubric evaluation",
    version="0.1.0"
)

app.include_router(router)
app.include_router(resume_router)
app.include_router(grading_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
