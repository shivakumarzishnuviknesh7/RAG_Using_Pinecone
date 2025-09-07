# FastAPI backend service
# - /ingest : store chat messages + windows in Pinecone
# - /ask    : retrieve from Pinecone + call OpenAI LLM


from typing import List, Optional, Dict, Any
from datetime import datetime
import re

from fastapi import FastAPI
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware

from settings import settings
from schema import QueryResult, ChatMessage, Role
from retriever import retrieve_for_user, build_context_snippets
from chat_ingest_realtime import ingest_turn_with_windows

from openai import OpenAI

# ---------- OpenAI client ----------
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)

# ---------- FastAPI app ----------
app = FastAPI(title="Clara RAG Service", version="1.2.0")

# CORS: open in dev, tighten in prod
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.APP_ENV == "dev" else [],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)

# ---------- Request/Response models ----------
class AskRequest(BaseModel):
    user_id: str = Field(..., description="Pseudonymous ID")
    query: str = Field(..., description="User's question")
    top_k: Optional[int] = Field(default=None)
    filter: Optional[Dict[str, Any]] = Field(default=None, description="Pinecone metadata filter")

class Citation(BaseModel):
    id: Optional[str]
    score: float
    user_id: Optional[str]
    convo_id: Optional[str]
    msg_id: Optional[str]
    role: Optional[str]
    timestamp: Optional[str]

class AskResponse(BaseModel):
    answer: str
    citations: List[Citation]
    context_preview: str

# ---------- Ingest models (NEW) ----------
class IngestRequest(BaseModel):
    user_id: str
    convo_id: str
    msg_id: str
    role: str          # "user" or "assistant"
    text: str
    timestamp: Optional[str] = None  # ISO8601 or None
    lang: Optional[str] = "en"

class IngestResponse(BaseModel):
    stored_single: str
    stored_windows: List[str]

# ---------- Prompt helper ----------
def build_prompt(query: str, context: str) -> str:
    return (
        "You are CLARA, a friendly and supportive assistant. "
        "You must always ground your responses in the provided chat context. "
        "Follow these rules:\n"
        "1. If the user shares a fact (e.g., 'my name is Clara', 'I live in Hannover'), "
        "acknowledge and confirm it politely.\n"
        "2. If the user asks a question, answer only using the retrieved context. "
        "If the context does not contain the answer, say politely that you don’t know yet.\n"
        "3. When context includes multiple turns, feel free to summarize or connect them.\n"
        "4. Be concise, clear, and encouraging in tone.\n"
        "5. If the topic is medical, avoid diagnosis; suggest seeing a clinician if needed.\n\n"
        f"### Context\n{context}\n\n"
        f"### User input\n{query}\n"
    )


# ---------- Light PII scrub for safety ----------
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3,4}[\s-]?\d{4}\b")

def maybe_scrub(text: str) -> str:
    if not settings.SCRUB_PII:
        return text
    text = EMAIL_RE.sub("[email]", text)
    text = PHONE_RE.sub("[phone]", text)
    return text

# ---------- LLM call ----------
def call_llm(prompt: str) -> str:
    resp = openai_client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a precise, citation-friendly assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=settings.MAX_OUTPUT_TOKENS,
    )
    return resp.choices[0].message.content.strip()

# ---------- Citations ----------
def to_citations(results: List[QueryResult]) -> List[Citation]:
    cits: List[Citation] = []
    for r in results:
        md = r.metadata or {}
        cits.append(
            Citation(
                id=r.id,
                score=float(r.score),
                user_id=md.get("user_id"),
                convo_id=md.get("convo_id"),
                msg_id=md.get("msg_id"),
                role=md.get("role"),
                timestamp=md.get("timestamp"),
            )
        )
    return cits

# ---------- API: Ask ----------
@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    hits: List[QueryResult] = retrieve_for_user(
        user_id=req.user_id,
        query_text=req.query,
        top_k=req.top_k,
        metadata_filter=req.filter,
    )

    context_raw = build_context_snippets(hits, char_limit=settings.CONTEXT_CHAR_LIMIT)
    context = maybe_scrub(context_raw)

    prompt = build_prompt(req.query, context)
    answer = call_llm(prompt)

    citations = to_citations(hits)
    return AskResponse(answer=answer, citations=citations, context_preview=context)

# ---------- API: Ingest (NEW) ----------
@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    # parse timestamp if supplied, else now()
    try:
        ts = datetime.fromisoformat(req.timestamp) if req.timestamp else datetime.utcnow()
    except Exception:
        ts = datetime.utcnow()

    msg = ChatMessage(
        user_id=req.user_id,
        convo_id=req.convo_id,
        msg_id=req.msg_id,
        role=Role(req.role),       # validates "user" or "assistant"
        text=req.text,
        timestamp=ts,
        lang=req.lang,             # "en" / "de"
    )
    result = ingest_turn_with_windows(msg)  # stores single turn + sliding windows
    return IngestResponse(**result)

# ---------- Local run ----------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
