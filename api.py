from fastapi import FastAPI
from pydantic import BaseModel
from agent import crew
import rag

app = FastAPI(title="Legal Tax & GST Agentic RAG API")


class Question(BaseModel):
    question: str
    history: str = ""


@app.get("/")
def home():
    return {
        "message": "Legal Tax & GST Agentic RAG API is running. POST your question to /ask"
    }


@app.post("/ask")
def ask(body: Question):
    result = crew.kickoff(inputs={"history": body.history, "question": body.question})
    return {"question": body.question, "answer": result.raw}


@app.get("/sources")
def get_sources():
    return {
        "docs_dir": rag.resolve_docs_dir(),
        "sources": rag.get_indexed_sources(),
    }
