import streamlit as st
import requests
import os
import time

API_HOST = os.getenv("API_HOST", "app")  # use Docker service name
API_PORT = os.getenv("API_PORT", "8000")
API_URL = f"http://{API_HOST}:{API_PORT}"

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="centered")
st.title("📄 RAG Chatbot (Local PDF + Ollama)")

# File uploader
uploaded_file = st.file_uploader("Upload a PDF to index", type=["pdf"])
if uploaded_file:
    with st.spinner("Uploading and indexing..."):
        for _ in range(10):  # retry up to 10 times
            try:
                res = requests.post(
                    f"{API_URL}/upload_pdf",
                    files={"file": (uploaded_file.name, uploaded_file, "application/pdf")},
                    timeout=3000
                )
                if res.status_code == 200:
                    st.success("PDF indexed successfully!")
                    break
            except requests.exceptions.RequestException:
                time.sleep(2)
        else:
            st.error("Failed to reach backend. Try again later.")

# Chat messages
if "messages" not in st.session_state:
    st.session_state.messages = []

for role, content in st.session_state.messages:
    with st.chat_message(role):
        st.markdown(content)

# Input box
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retry logic for /ask endpoint
    answer = "Backend not ready yet."
    for _ in range(10):
        try:
            resp = requests.get(f"{API_URL}/ask", params={"q": prompt}, timeout=3000)
            if resp.status_code == 200:
                answer = resp.json().get("answer", "")
                break
        except requests.exceptions.RequestException:
            time.sleep(2)

    with st.chat_message("assistant"):
        st.markdown(answer)
        st.session_state.messages.append(("assistant", answer))
