"""
Streamlit UI for RAG PDF Assistant
- Upload a PDF
- Ask questions about its content
- View AI answers with source page references
"""
import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="RAG PDF Assistant",
    page_icon="📄",
    layout="centered"
)

st.title("📄 RAG PDF Assistant")
st.markdown("Upload any PDF and ask questions about its content — powered by AI.")

# ── Health check banner ──────────────────────────────────────────────────────
try:
    r = requests.get(f"{API_URL}/health", timeout=3)
    if r.status_code == 200:
        st.success("✅ API is online")
    else:
        st.error("❌ API returned an error")
except Exception:
    st.error("❌ Cannot connect to API. Make sure the FastAPI server is running.")

st.divider()

# ── Step 1: Upload PDF ───────────────────────────────────────────────────────
st.subheader("Step 1 — Upload your PDF")
uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_file:
    if st.button("📥 Index PDF"):
        with st.spinner("Reading and indexing PDF... this may take 30-60 seconds"):
            files    = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
            response = requests.post(f"{API_URL}/ingest", files=files)

        if response.status_code == 200:
            data = response.json()
            st.success(
                f"✅ **{data['filename']}** indexed successfully!\n\n"
                f"📃 Pages: **{data['pages']}** | 🔢 Chunks: **{data['chunks']}**"
            )
            st.session_state["pdf_indexed"] = True
            st.session_state["pdf_name"]    = data["filename"]
        else:
            st.error(f"❌ Error: {response.json().get('detail', 'Unknown error')}")

st.divider()

# ── Step 2: Ask Questions ────────────────────────────────────────────────────
st.subheader("Step 2 — Ask a question")

if st.session_state.get("pdf_indexed"):
    st.info(f"📄 Answering questions from: **{st.session_state.get('pdf_name', 'your PDF')}**")

question = st.text_input(
    "Type your question here",
    placeholder="e.g. What is the main conclusion of this document?"
)

if st.button("🔍 Get Answer", key="ask_btn"):
    if not question.strip():
        st.warning("Please type a question first.")
    else:
        with st.spinner("Searching document and generating answer..."):
            response = requests.post(
                f"{API_URL}/ask",
                json={"question": question}
            )

        if response.status_code == 200:
            data = response.json()

            st.markdown("### 💡 Answer")
            st.write(data["answer"])

            col1, col2 = st.columns(2)
            with col1:
                st.metric("⏱ Latency", f"{data['latency_ms']} ms")
            with col2:
                pages = ", ".join(str(p) for p in data["sources"]) if data["sources"] else "N/A"
                st.metric("📖 Source Pages", pages)
        else:
            st.error(f"❌ Error: {response.json().get('detail', 'Unknown error')}")

st.divider()
st.caption("Built with LangChain · ChromaDB · Groq LLM · FastAPI · Streamlit")
