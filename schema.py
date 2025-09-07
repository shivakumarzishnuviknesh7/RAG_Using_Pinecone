# Data schemas (Pydantic models)
# - ChatMessage, QueryResult, etc.
# - Converts messages to Pinecone vectors


from __future__ import annotations
from enum import Enum
from typing import Dict, List, Optional
from datetime import datetime
import hashlib
from pydantic import BaseModel, Field, validator


# ---------- Enums ----------
class Role(str, Enum):
    user = "user"
    assistant = "assistant"
    system = "system"


class Lang(str, Enum):
    en = "en"
    de = "de"
    unknown = "unknown"


# ---------- Core message ----------
class ChatMessage(BaseModel):
    user_id: str = Field(..., description="Pseudonymous internal ID; do NOT store emails/phones.")
    convo_id: str = Field(..., description="Conversation/session identifier.")
    msg_id: str = Field(..., description="Unique id for the message (upstream or generated).")
    role: Role
    text: str
    timestamp: datetime
    lang: Lang = Lang.unknown

    @validator("text")
    def non_empty_text(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("text must be non-empty")
        return v.strip()


# ---------- What we upsert to Pinecone ----------
class VectorRecord(BaseModel):
    id: str = Field(..., description="Deterministic id to ensure idempotent upserts.")
    vector: List[float] = Field(..., description="Embedding vector.")
    metadata: Dict[str, str | int | float | bool] = Field(
        ...,
        description=(
            "Flattened metadata stored alongside the vector. "
            "Suggested keys: user_id, convo_id, msg_id, role, timestamp, lang, source, tokens, text"
        ),
    )
    text: str = Field(..., description="Original message text (for reconstruction/citations).")


# ---------- Query result (used by retriever/rag_service) ----------
class QueryResult(BaseModel):
    id: Optional[str]
    score: float = 0.0
    text: str = ""
    metadata: Dict[str, str | int | float | bool] = {}


# ---------- ID helpers ----------
def text_hash(text: str) -> str:
    """Stable, short hash for dedup/idempotency (not for security)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def make_vector_id(user_id: str, convo_id: str, msg_id: str, text: str) -> str:
    """Deterministic vector id: user:convo:msg:hash(text)."""
    return f"{user_id}:{convo_id}:{msg_id}:{text_hash(text)}"


def user_namespace(user_id: str) -> str:
    """Per-user isolation namespace (recommended)."""
    return f"user_{user_id}"


# ---------- Build a VectorRecord from a ChatMessage + embedding ----------
def vector_record_from_chat(
    msg: ChatMessage,
    embedding: List[float],
    source: str = "chat",
    tokens: Optional[int] = None,
) -> VectorRecord:
    vid = make_vector_id(msg.user_id, msg.convo_id, msg.msg_id, msg.text)
    meta: Dict[str, str | int | float | bool] = {
        "user_id": msg.user_id,
        "convo_id": msg.convo_id,
        "msg_id": msg.msg_id,
        "role": msg.role.value,
        "timestamp": msg.timestamp.isoformat(),
        "lang": msg.lang.value,
        "source": source,
        # IMPORTANT: store the text in metadata for direct retrieval
        "text": msg.text,
    }
    if tokens is not None:
        meta["tokens"] = int(tokens)

    return VectorRecord(id=vid, vector=embedding, metadata=meta, text=msg.text)
