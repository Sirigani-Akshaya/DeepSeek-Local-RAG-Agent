# backend/main.py

import os
import sys

# ── MUST be first — fixes imports when running from root folder ──
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import shutil
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from ingest import build_vector_store
from retriever import answer_question
from llm import ask_deepseek

load_dotenv()

app = FastAPI(title="DeepSeek Local RAG Agent")

# ── Serve frontend ────────────────────────────────────────
FRONTEND_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
app.mount("/static", StaticFiles(directory=FRONTEND_PATH), name="static")


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(FRONTEND_PATH, "index.html"))


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    if not file.filename.endswith((".pdf", ".txt", ".docx")):
        raise HTTPException(status_code=400, detail="Only PDF, TXT and DOCX files are supported.")

    
    if file.filename.endswith(".pdf"):
        suffix = ".pdf"
    elif file.filename.endswith(".docx"):
        suffix = ".docx"
    else:
        suffix = ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = build_vector_store(tmp_path)
        return {"status": "success", "message": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


class QuestionRequest(BaseModel):
    question: str


@app.post("/ask")
async def ask_question(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    prompt_or_error = answer_question(request.question)

    if prompt_or_error == "ERROR_NO_STORE":
        return {
            "status": "error",
            "answer": "Please upload a document first before asking questions."
        }

    answer = ask_deepseek(prompt_or_error)
    return {"status": "success", "answer": answer}


@app.get("/health")
def health_check():
    return {"status": "running", "model": os.getenv("LLM_MODEL")}