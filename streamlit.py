# streamlit_app.py

import streamlit as st
import requests
import time

ASK_URL = "http://127.0.0.1:8000/ask"
RESULT_URL = "http://127.0.0.1:8000/result"

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 RAG-based Chatbot")
st.caption("Ask questions based on your uploaded documents")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
user_query = st.chat_input("Ask a question...")

if user_query:
    # Show user message
    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )
    with st.chat_message("user"):
        st.markdown(user_query)

    # Call backend (non-blocking)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Step 1: submit task
                resp = requests.post(
                    ASK_URL,
                    json={"query": user_query},
                    timeout=10
                )
                resp.raise_for_status()
                task_id = resp.json()["task_id"]

                # Step 2: poll for result
                answer = None
                while True:
                    time.sleep(2)
                    r = requests.get(f"{RESULT_URL}/{task_id}", timeout=10)
                    r.raise_for_status()

                    status = r.json()["status"]
                    if status != "processing":
                        answer = status
                        break

            except Exception as e:
                answer = f"Error: {e}"

        st.markdown(answer)

    # Save assistant response
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
