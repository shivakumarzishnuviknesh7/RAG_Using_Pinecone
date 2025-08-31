
from typing import Optional, List
from datetime import datetime

from settings import settings
from schema import ChatMessage, vector_record_from_chat, user_namespace, Role

from pinecone import Pinecone
from openai import OpenAI


# -------------------- SDK clients (init once) --------------------
pc = Pinecone(api_key=settings.PINECONE_API_KEY)
index = pc.Index(settings.PINECONE_INDEX)

openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)

ALLOWED_ROLES = {Role.user, Role.assistant}


# -------------------- Embedding helper --------------------
def _embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of strings with the configured embedding model.
    Returns a list of vectors (same order).
    """
    if not texts:
        return []
    resp = openai_client.embeddings.create(
        input=texts,
        model=settings.EMBEDDING_MODEL,
    )
    # OpenAI returns .data in the same order as input
    return [d.embedding for d in resp.data]


# -------------------- Ingest a single chat message --------------------
def ingest_message(msg: ChatMessage, tokens: Optional[int] = None) -> str:
    """
    Take one chat turn, embed it (OpenAI), and upsert into Pinecone (v3).
    - Only stores role in {user, assistant}; returns "" if skipped.
    - Returns the vector_id stored (or "" if skipped).
    """
    if msg.role not in ALLOWED_ROLES:
        # Skip system messages by policy
        return ""

    # 1) Embed
    vec = _embed_texts([msg.text])[0]

    # 2) Wrap with deterministic id + metadata (includes original text)
    record = vector_record_from_chat(msg, vec, tokens=tokens)

    # 3) Upsert (per-user namespace isolation)
    index.upsert(
        vectors=[{
            "id": record.id,
            "values": record.vector,
            "metadata": record.metadata,
        }],
        namespace=user_namespace(msg.user_id),
    )

    return record.id


# -------------------- Quick local test --------------------
if __name__ == "__main__":
    # Example message (user turn)
    sample = ChatMessage(
        user_id="u123",
        convo_id="c45",
        msg_id="m678",
        role=Role.user,
        text="Hello doctor, I feel pain in my knee.",
        timestamp=datetime.utcnow(),
        lang="en",
    )
    vid = ingest_message(sample)
    ns = user_namespace(sample.user_id)
    print(f"Stored message id={vid or '<skipped>'} in namespace={ns}")
