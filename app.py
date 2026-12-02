"""Campus Knowledge Assistant - Streamlit interface.

Run with:  streamlit run app.py
"""
import os

import streamlit as st

from src import config, loader, rag

st.set_page_config(page_title="Campus Knowledge Assistant", page_icon="🎓")
st.title("🎓 Campus Knowledge Assistant")
st.caption("Ask questions about your college documents. Answers come only from the documents you provide.")

if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY not found. Copy .env.example to .env and add your key, then restart.")
    st.stop()

# ---------------- Sidebar: documents + settings ----------------
with st.sidebar:
    st.header("1. Documents")
    mode = st.radio("Source", ["Use sample documents", "Upload my own (PDF/TXT)"])
    uploaded = None
    if mode.startswith("Upload"):
        uploaded = st.file_uploader("Upload at least 3 files", type=["pdf", "txt"], accept_multiple_files=True)

    st.header("2. Settings")
    chunk_size = st.slider("Chunk size (characters)", 200, 2000, config.CHUNK_SIZE, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 500, config.CHUNK_OVERLAP, 50)
    top_k = st.slider("Chunks retrieved (top-k)", 1, 10, config.TOP_K)

    build = st.button("Build index", type="primary")

if build:
    if chunk_overlap >= chunk_size:
        st.sidebar.error("Overlap must be smaller than chunk size.")
    else:
        try:
            with st.spinner("Reading documents and creating embeddings..."):
                if mode.startswith("Upload"):
                    if not uploaded:
                        raise ValueError("Please upload at least one file.")
                    docs = loader.load_uploaded(uploaded)
                else:
                    docs = loader.load_folder(config.DOCS_DIR)
                chunks = loader.split_documents(docs, chunk_size, chunk_overlap)
                st.session_state.store = rag.build_vectorstore(chunks)
                st.session_state.files = sorted({d.metadata["source"] for d in docs})
                st.session_state.n_chunks = len(chunks)
                st.session_state.history = []
        except Exception as e:  # show a readable message instead of a traceback
            st.sidebar.error(f"Could not build index: {e}")

if "store" not in st.session_state:
    st.info("Choose documents in the sidebar and click **Build index** to begin.")
    st.stop()

files = st.session_state.files
st.sidebar.success(f"Indexed {len(files)} file(s), {st.session_state.n_chunks} chunks")
if len(files) < 3:
    st.sidebar.warning("The assignment expects at least 3 documents.")
with st.sidebar.expander("Indexed files"):
    for f in files:
        st.write("•", f)

# ---------------- Chat area ----------------
for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.write(turn["content"])
        if turn.get("sources"):
            st.caption("Sources: " + ", ".join(turn["sources"]))

question = st.chat_input("Ask a question, e.g. What is the minimum attendance for exams?")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                result = rag.answer_question(st.session_state.store, question, k=top_k)
            st.write(result["answer"])
            if result["sources"]:
                st.caption("Sources: " + ", ".join(result["sources"]))
            with st.expander("Retrieved excerpts (lower distance = more similar)"):
                for ex in result["excerpts"]:
                    st.markdown(f"**{ex['source']}** — distance {ex['distance']:.3f}")
                    st.text(ex["text"])
            st.session_state.history.append(
                {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
            )
        except Exception as e:
            st.error(f"Something went wrong while answering: {e}")
