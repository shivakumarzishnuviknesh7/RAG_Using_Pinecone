# Streamlit frontend for CLARA
# - Handles chat UI
# - Calls FastAPI backend for ingest + ask


import os
import uuid
import datetime
import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

RAG_URL = os.getenv("RAG_URL", "http://127.0.0.1:8000/ask")
INGEST_URL = RAG_URL.replace("/ask", "/ingest")  # derive /ingest from /ask

st.set_page_config(page_title="CLARA — Personalized RAG", layout="centered")
st.title("CLARA — Personalized RAG")

# --- Sidebar ---
with st.sidebar:
    st.header("Settings")
    user_id = st.text_input("User ID", value="u123")
    convo_id = st.text_input("Conversation ID", value="c-local")
    top_k = st.number_input("Top-K", min_value=1, max_value=20, value=8, step=1)
    include_windows = st.checkbox("Include window chunks (better recall)", value=True)
    show_context = st.checkbox("Show context preview", value=True)
    show_citations = st.checkbox("Show citations JSON", value=False)
    st.markdown("---")
    st.caption(f"Backend: `{RAG_URL}`")

# --- Session State for chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Helper: auto-ingest one turn ---
def _ingest(role: str, text: str, *, user_id: str, convo_id: str):
    try:
        httpx.post(
            INGEST_URL,
            json={
                "user_id": user_id,
                "convo_id": convo_id,
                "msg_id": f"m-{role}-{uuid.uuid4().hex[:8]}",
                "role": role,  # "user" or "assistant"
                "text": text,
                "timestamp": datetime.datetime.utcnow().isoformat(),
                "lang": "en",
            },
            timeout=30.0,
        )
    except Exception as e:
        # Non-fatal – notify but continue the chat
        st.toast(f"Ingest {role} failed: {e}", icon="⚠️")

# --- Existing messages (render) ---
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# --- Input box ---
prompt = st.chat_input("Ask CLARA…")
if prompt:
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Ingest the user's turn (single + sliding windows on backend)
    _ingest("user", prompt, user_id=user_id, convo_id=convo_id)

    # Build role filter according to toggle
    role_filter = {"role": {"$in": ["user", "assistant", "window"]}} if include_windows \
                  else {"role": {"$in": ["user", "assistant"]}}

    # Call backend for an answer
    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            payload = {
                "user_id": user_id,
                "query": prompt,
                "top_k": int(top_k),
                "filter": role_filter,  # <- key bit: tells backend to include/exclude windows
            }
            resp = httpx.post(RAG_URL, json=payload, timeout=60.0)
            resp.raise_for_status()
            data = resp.json()

            answer = (data.get("answer") or "").strip() or "_No answer returned._"
            placeholder.markdown(answer)

            # Append to history
            st.session_state.messages.append({"role": "assistant", "content": answer})

            # Ingest the assistant's turn too
            _ingest("assistant", answer, user_id=user_id, convo_id=convo_id)

            # Debug panes
            if show_context:
                with st.expander("Context preview"):
                    st.code(data.get("context_preview", ""), language="markdown")
            if show_citations:
                with st.expander("Citations"):
                    st.json(data.get("citations", []))

        except Exception as e:
            placeholder.error(f"Request failed: {e}")
