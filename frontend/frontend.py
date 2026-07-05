"""
Streamlit frontend for the e-commerce agentic RAG assistant.

Talks to the FastAPI backend over HTTP — run the backend first:
    uvicorn main:app --reload --port 8000
Then run this:
    streamlit run streamlit_app.py
"""

import uuid

import requests
import streamlit as st

BACKEND_URL = "http://localhost:8000/chat"
RESET_URL = "http://localhost:8000/reset"

st.set_page_config(page_title="Shopping Assistant", page_icon="🛍️")
st.title("Shopping assistant")
st.caption(
    "Agentic RAG over your product catalog — powered by a local qwen3.5:4b model."
)

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    if st.button("New conversation"):
        try:
            requests.post(
                RESET_URL, json={"session_id": st.session_state.session_id}, timeout=10
            )
        except requests.exceptions.ConnectionError:
            pass  # backend may already be down — clearing local state is still useful
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

# Replay chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("trace"):
            with st.expander("How it got this answer"):
                for step in msg["trace"]:
                    if step["type"] == "tool_call":
                        st.markdown(f"**Called** `{step['tool']}`")
                        st.code(step["arguments"], language="json")
                    elif step["type"] == "tool_result":
                        st.markdown("**Result:**")
                        st.code(step["content"], language="text")
                    elif step["type"] == "error":
                        st.warning(step["message"])

# New user input
user_input = st.chat_input("What are you shopping for?")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Deciding what to look up..."):
            try:
                response = requests.post(
                    BACKEND_URL,
                    json={
                        "session_id": st.session_state.session_id,
                        "query": user_input,
                    },
                    timeout=120,
                )
                response.raise_for_status()
                data = response.json()
                answer = data["answer"]
                trace = data.get("trace", [])
            except requests.exceptions.ConnectionError:
                answer = "Couldn't reach the backend. Is `uvicorn main:app --port 8000` running?"
                trace = []
            except requests.exceptions.Timeout:
                answer = "The local model took too long to respond. Try a simpler question or check Ollama is running."
                trace = []
            except Exception as e:
                answer = f"Something went wrong: {e}"
                trace = []

        st.markdown(answer)
        if trace:
            with st.expander("How it got this answer"):
                for step in trace:
                    if step["type"] == "tool_call":
                        st.markdown(f"**Called** `{step['tool']}`")
                        st.code(step["arguments"], language="json")
                    elif step["type"] == "tool_result":
                        st.markdown("**Result:**")
                        st.code(step["content"], language="text")
                    elif step["type"] == "error":
                        st.warning(step["message"])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "trace": trace}
    )
