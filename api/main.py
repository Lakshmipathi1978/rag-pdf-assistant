"""
FastAPI Backend for RAG PDF Assistant
Endpoints:
  POST /ingest  - upload and index a PDF
  POST /ask     - ask a question about the indexed PDF
  GET  /health  - health check
"""
import os, shutil, time
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_engine import ingest_pdf, answer_question

app = FastAPI(
    title="RAG PDF Assistant",
    description="Upload a PDF and ask questions about it using AI",
    version="1.0.0"
)

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class QuestionRequest(BaseModel):
    question: str


class QuestionResponse(BaseModel):
    answer:     str
    sources:    list
    latency_ms: float


@app.get("/health")
def health():
    return {"status": "ok", "service": "rag-pdf-assistant"}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    """Upload a PDF and index it into ChromaDB."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save uploaded file
    save_path = UPLOAD_DIR / file.filename
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Ingest into vector store
    try:
        result = ingest_pdf(str(save_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "filename": file.filename,
        "pages":    result["pages"],
        "chunks":   result["chunks"],
        "message":  "PDF successfully indexed! You can now ask questions."
    }


@app.post("/ask", response_model=QuestionResponse)
def ask(request: QuestionRequest):
    """Ask a question about the indexed PDF."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    start = time.time()
    try:
        result = answer_question(request.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency_ms = round((time.time() - start) * 1000, 1)

    return QuestionResponse(
        answer=result["answer"],
        sources=result["sources"],
        latency_ms=latency_ms
    )
