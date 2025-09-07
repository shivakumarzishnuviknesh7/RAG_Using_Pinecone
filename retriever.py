# Retriever logic
# - Embed query
# - Search Pinecone
# - Build context snippet for LLM



from typing import List, Optional, Dict
from settings import settings
from schema import QueryResult, user_namespace

from pinecone import Pinecone
from openai import OpenAI

# ---- Init once ----
pc = Pinecone(api_key=settings.PINECONE_API_KEY)
index = pc.Index(settings.PINECONE_INDEX)
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)

# ---- Embedding for queries ----
def _embed_query(text: str) -> List[float]:
    resp = openai_client.embeddings.create(
        input=[text],
        model=settings.EMBEDDING_MODEL,  # e.g., text-embedding-3-small (1536)
    )
    return resp.data[0].embedding

# ---- Optional: AND-merge Pinecone metadata filters ----
def _merge_filters(base: Optional[Dict], extra: Optional[Dict]) -> Optional[Dict]:
    if not base and not extra:
        return None
    base = base.copy() if base else {}
    extra = extra.copy() if extra else {}
    base.update(extra)  # simple AND merge; if duplicate keys, extra wins
    return base

# ---- Retrieve results for a user ----
def retrieve_for_user(
    user_id: str,
    query_text: str,
    top_k: Optional[int] = None,
    metadata_filter: Optional[dict] = None,
) -> List[QueryResult]:
    k = top_k or settings.DEFAULT_TOP_K
    qvec = _embed_query(query_text)
    ns = user_namespace(user_id)

    # Always restrict to user/assistant only
    role_filter = {"role": {"$in": ["user", "assistant","window"]}}
    use_filter = _merge_filters(role_filter, metadata_filter)

    res = index.query(
        vector=qvec,
        top_k=k,
        namespace=ns,
        include_values=False,
        include_metadata=True,
        filter=use_filter,
    )

    results: List[QueryResult] = []
    for m in getattr(res, "matches", []) or []:
        md = getattr(m, "metadata", {}) or {}
        text = md.get("text", "") or ""
        results.append(
            QueryResult(
                id=getattr(m, "id", None),
                score=float(getattr(m, "score", 0.0) or 0.0),
                text=text,
                metadata=md,
            )
        )
    return results

# ---- Build context string for the LLM ----
def build_context_snippets(results: List[QueryResult], char_limit: int = None) -> str:
    limit = char_limit or settings.CONTEXT_CHAR_LIMIT
    seen = set()
    parts: List[str] = []

    for r in results:
        key = (r.metadata.get("convo_id"), r.metadata.get("msg_id"))
        if key in seen:
            continue
        seen.add(key)

        role = r.metadata.get("role", "user")
        ts = r.metadata.get("timestamp", "")
        snippet = (r.text or "").strip()
        if not snippet:
            continue
        parts.append(f"[{role} @ {ts}] {snippet}")
        if sum(len(p) for p in parts) > limit:
            break

    return "\n".join(parts)

# ---- Quick local test ----
if __name__ == "__main__":
    user = "u123"
    query = "knee pain after running"
    hits = retrieve_for_user(user, query, top_k=5)
    print("Top results:")
    for h in hits:
        print(round(h.score, 4), h.metadata.get("msg_id"), h.text[:100], "…")
    print("\nContext preview:\n", build_context_snippets(hits)[:600])
