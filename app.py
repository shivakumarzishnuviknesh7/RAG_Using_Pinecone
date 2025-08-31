import os
import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

RAG_URL = os.getenv("RAG_URL", "http://127.0.0.1:8000/ask")

st.set_page_config(page_title="CLARA — Personalized RAG", layout="centered")
st.title("CLARA — Personalized RAG")

# --- Sidebar ---
with st.sidebar:
    st.header("Settings")
    user_id = st.text_input("User ID", value="u123")
    top_k = st.number_input("Top-K", min_value=1, max_value=20, value=8, step=1)
    show_context = st.checkbox("Show context preview", value=True)
    show_citations = st.checkbox("Show citations JSON", value=False)
    st.markdown("---")
    st.caption(f"Backend: `{RAG_URL}`")

# --- Session State for chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []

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

    # Call backend
    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            payload = {"user_id": user_id, "query": prompt, "top_k": int(top_k)}
            resp = httpx.post(RAG_URL, json=payload, timeout=60.0)
            resp.raise_for_status()
            data = resp.json()

            answer = data.get("answer", "").strip()
            if not answer:
                answer = "_No answer returned._"
            placeholder.markdown(answer)

            # Append to history
            st.session_state.messages.append({"role": "assistant", "content": answer})

            # Debug panes
            if show_context:
                with st.expander("Context preview"):
                    st.code(data.get("context_preview", ""), language="markdown")
            if show_citations:
                with st.expander("Citations"):
                    st.json(data.get("citations", []))

        except Exception as e:
            placeholder.error(f"Request failed: {e}")
