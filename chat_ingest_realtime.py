# Manual ingestion script
# - Embeds messages
# - Stores single + sliding window vectors in Pinecone


from __future__ import annotations

from typing import Optional, List, Deque, Dict
from datetime import datetime
from collections import defaultdict, deque

from settings import settings
from schema import ChatMessage, vector_record_from_chat, user_namespace, Role

from pinecone import Pinecone
from openai import OpenAI

# --- window helpers ---
from window_builder import (
    windows_ending_at, should_keep_window, join_window_text, window_key
)

# -------------------- SDK clients (init once) --------------------
pc = Pinecone(api_key=settings.PINECONE_API_KEY)
index = pc.Index(settings.PINECONE_INDEX)

openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)

ALLOWED_ROLES = {Role.user, Role.assistant}

# -------------------- Simple in-memory convo buffers + dedupe set --------------------
# Stores recent user/assistant texts per conversation (for window building).
# In production you might rebuild from DB or pass in the recent turns explicitly.
_CONVO_TURNS: Dict[str, Deque[str]] = defaultdict(lambda: deque(maxlen=20))
# Global dedupe for this process (avoid re-embedding identical normalized windows).
_DEDUP_KEYS: set[str] = set()


# -------------------- Embedding helpers --------------------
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
    return [d.embedding for d in resp.data]


def _embed_text(text: str) -> List[float]:
    return _embed_texts([text])[0]


def _upsert_vector(id_: str, vec: List[float], metadata: dict, namespace: str) -> None:
    index.upsert(
        vectors=[{"id": id_, "values": vec, "metadata": metadata}],
        namespace=namespace,
    )


# -------------------- Ingest a single chat message (original behavior) --------------------
def ingest_message(msg: ChatMessage, tokens: Optional[int] = None) -> str:
    """
    Take one chat turn, embed it, and upsert into Pinecone (v3).
    - Only stores role in {user, assistant}; returns "" if skipped.
    """
    if msg.role not in ALLOWED_ROLES:
        # Skip system messages by policy
        return ""

    # 1) Embed
    vec = _embed_text(msg.text)

    # 2) Wrap with deterministic id + metadata (includes original text)
    record = vector_record_from_chat(msg, vec, tokens=tokens)

    # 3) Upsert (per-user namespace isolation)
    _upsert_vector(record.id, record.vector, record.metadata, user_namespace(msg.user_id))

    return record.id


# -------------------- Ingest + Sliding-window sub-conversations (NEW) --------------------
def ingest_turn_with_windows(msg: ChatMessage, tokens: Optional[int] = None) -> dict:
    """
    Ingest one turn (user/assistant) AND generate sliding windows that end at this turn.
    - Skips system role.
    - Dedupe exact-normalized windows.
    - Stores both: single-turn vector AND any qualifying window vectors.
    Returns a small summary dict: {"stored_single": str, "stored_windows": [ids...]}.
    """
    if msg.role not in ALLOWED_ROLES:
        return {"stored_single": "", "stored_windows": []}

    ns = user_namespace(msg.user_id)

    # 1) Append to local convo buffer (user/assistant only)
    convo_key = f"{msg.user_id}:{msg.convo_id}"
    _CONVO_TURNS[convo_key].append(msg.text)

    # 2) Single-turn ingest (same as before)
    single_vec = _embed_text(msg.text)
    single_record = vector_record_from_chat(msg, single_vec, tokens=tokens)
    _upsert_vector(single_record.id, single_record.vector, single_record.metadata, ns)

    stored_windows: List[str] = []

    # 3) Build windows that end at this turn (sizes 2..4 by default)
    turns_list = list(_CONVO_TURNS[convo_key])
    end_idx = len(turns_list) - 1

    for start, end, wturns in windows_ending_at(turns_list, end_idx, min_size=2, max_size=4):
        # Keep rule: skip too short/low-signal windows
        if not should_keep_window(wturns, min_turns=2, min_chars=20):
            continue

        # Dedupe by normalized window key
        key = window_key(wturns)
        if key in _DEDUP_KEYS:
            continue
        _DEDUP_KEYS.add(key)

        # Prepare deterministic vector id and metadata
        joined = join_window_text(wturns)  # normalized "t1 | t2 | t3"
        vec_id = f"{msg.user_id}:{msg.convo_id}:win{start}-{end}:{key}"

        meta = {
            "user_id": msg.user_id,
            "convo_id": msg.convo_id,
            "msg_id": f"win-{start}-{end}",
            "role": "window",                 # mark as window so you can filter/include
            "timestamp": msg.timestamp.isoformat(),
            "lang": msg.lang.value,
            "source": "chat_window",
            "window_size": end - start + 1,
            "start_turn_index": start,
            "end_turn_index": end,
            # IMPORTANT: store the joined window text for retrieval
            "text": joined,
        }

        # 4) Embed + upsert the window text
        wvec = _embed_text(joined)
        _upsert_vector(vec_id, wvec, meta, ns)
        stored_windows.append(vec_id)

    return {"stored_single": single_record.id, "stored_windows": stored_windows}


# -------------------- Quick local tests --------------------
if __name__ == "__main__":
    # Example 1: original single-turn ingest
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
    print(f"[single] Stored message id={vid or '<skipped>'} in namespace={ns}")

    # Example 2: full sliding-window demo based on your pets/vacation dialogue
    convo = [
        (Role.user, "What is your pets name?"),
        (Role.assistant, "My dogs name is Perry"),
        (Role.user, "What breed is he?"),
        (Role.assistant, "Labradoodle. We picked him up during a vacation in Italy"),
        (Role.user, "tell me about this vacation"),
        (Role.assistant, "we went to Sicily"),
    ]
    user_id, convo_id = "u123", "cDemo"
    for i, (role, text) in enumerate(convo, start=1):
        msg = ChatMessage(
            user_id=user_id,
            convo_id=convo_id,
            msg_id=f"m{i}",
            role=role,
            text=text,
            timestamp=datetime.utcnow(),
            lang="en",
        )
        res = ingest_turn_with_windows(msg)
        print(f"[win] Turn {i} → single={bool(res['stored_single'])}, windows_added={len(res['stored_windows'])}")
