import os
import hashlib
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Campus Knowledge Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

load_dotenv()

# Keep college info.pdf in the same folder as app.py.
DEFAULT_PDF = "college info.pdf"
MODEL_NAME = "openai/gpt-oss-20b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3


# ---------------------------------------------------------------------------
# Simple dark UI matching the supplied reference image
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}

    .stApp {
        background: #0e1117;
        color: #f5f6fa;
    }

    .block-container {
        max-width: 1000px;
        padding-top: 2rem;
        padding-bottom: 6rem;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .hero {
        background: linear-gradient(110deg, #5638ed 0%, #7139e9 52%, #08b6d2 100%);
        padding: 1.35rem 1.5rem;
        border-radius: 16px;
        margin-bottom: 1rem;
    }

    .hero h1 {
        color: #ffffff;
        margin: 0;
        font-size: 1.75rem;
        font-weight: 750;
    }

    .hero p {
        color: rgba(255,255,255,0.92);
        margin: 0.55rem 0 0 0;
        font-size: 0.95rem;
    }

    .stat-card {
        background: #171c2e;
        border: 1px solid #252b42;
        border-radius: 12px;
        min-height: 66px;
        padding: 0.65rem 0.5rem;
        text-align: center;
    }

    .stat-number {
        color: #c5d2ff;
        font-size: 1.25rem;
        font-weight: 750;
        line-height: 1.35;
    }

    .stat-label {
        color: #91a4d7;
        font-size: 0.68rem;
        letter-spacing: 0.06em;
        margin-top: 0.2rem;
    }

    .active-document {
        color: #b8bdc9;
        font-size: 0.78rem;
        margin: 0.25rem 0 1.45rem 0;
    }

    .try-box {
        background: #183047;
        color: #54aaff;
        border-radius: 9px;
        padding: 0.82rem 1rem;
        font-size: 0.86rem;
        margin: 0.4rem 0 0.75rem 0;
    }

    [data-testid="stChatMessage"] {
        background: #171c2e;
        border: 1px solid #252b42;
        border-radius: 13px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.7rem;
    }

    /* Three full-width suggested-question cards */
    div.stButton > button {
        width: 100%;
        min-height: 50px;
        text-align: left;
        justify-content: flex-start;
        color: #f3f4f8;
        background: #171c2e;
        border: 1px solid #252b42;
        border-radius: 12px;
        padding: 0.65rem 0.9rem;
        font-size: 0.9rem;
    }

    div.stButton > button:hover {
        border-color: #5969b5;
        color: #ffffff;
        background: #1c2340;
    }

    [data-testid="stChatInput"] {
        border-color: #343746;
    }

    [data-testid="stSidebar"] {
        background: #111522;
        border-right: 1px solid #252b42;
    }

    .src-chip {
        display: inline-block;
        background: #20284a;
        color: #aabaff;
        border: 1px solid #303d70;
        border-radius: 999px;
        padding: 3px 10px;
        font-size: 0.72rem;
        margin: 3px 4px 3px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
PROMPT = PromptTemplate(
    input_variables=["context", "history", "question"],
    template="""
You are a Campus Knowledge Assistant.

Answer the question using only the information provided in the context.

Instructions:
1. Give clear, well-structured and simple answers (use bullet points when helpful).
2. Answer only from the provided context.
3. Do not make up information.
4. If the answer is not available, say that it was not found in the documents.
5. Do not mention unnecessary technical details.
6. Use the chat history only to understand follow-up questions.
7. Several candidate passages are given, ranked by relevance. Base your answer on
   the MOST relevant passage (Passage 1). Use the other passages only if
   Passage 1 does not contain the answer.
8. Give one single, final answer. Do not list or compare the passages.

Chat History:
{history}

Candidate passages (ranked by relevance, Passage 1 = most relevant):
{context}

Question:
{question}

Answer:
""",
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@st.cache_resource(show_spinner=False)
def build_vector_store(file_bytes: bytes, file_hash: str):
    """Load PDF, split its text, create embeddings and store chunks in Chroma."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        documents = PyPDFLoader(tmp_path).load()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)

    store = Chroma.from_documents(
        documents=chunks,
        embedding=load_embeddings(),
        collection_name=f"docs_{file_hash[:16]}",
    )
    return store, len(documents), len(chunks)


def get_llm(api_key: str, temperature: float):
    return ChatGroq(
        model=MODEL_NAME,
        temperature=temperature,
        groq_api_key=api_key,
    )


def format_history(messages, limit=6):
    recent = messages[-limit:]
    return "\n".join(
        f"{'User' if message['role'] == 'user' else 'Assistant'}: "
        f"{message['content']}"
        for message in recent
    ) or "None"


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ---------------------------------------------------------------------------
# Sidebar (collapsed when the app opens)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎓 Campus Assistant")
    st.caption("College information assistant")
    st.divider()

    st.markdown("### 🔑 API Key")
    env_key = os.getenv("GROQ_API_KEY")
    if not env_key:
        try:
            env_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            env_key = None

    key_input = st.text_input(
        "Groq API Key",
        type="password",
        value="",
        placeholder="Loaded from .env" if env_key else "gsk_...",
        label_visibility="collapsed",
    )
    groq_api_key = key_input or env_key

    st.markdown("### 📄 College PDF")
    uploaded = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        label_visibility="collapsed",
    )

    st.markdown("### ⚙️ Settings")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
    show_sources = st.toggle("Show sources", value=True)

    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🎓 Campus Knowledge Assistant</h1>
        <p>Explore college information, get instant answers, and make informed decisions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Select the college PDF
# ---------------------------------------------------------------------------
if uploaded is not None:
    pdf_bytes = uploaded.getvalue()
    pdf_name = uploaded.name
elif os.path.exists(DEFAULT_PDF):
    with open(DEFAULT_PDF, "rb") as pdf_file:
        pdf_bytes = pdf_file.read()
    pdf_name = DEFAULT_PDF
else:
    st.warning(
        "Upload your college PDF from the sidebar, or place "
        "`college info.pdf` in the same folder as app.py."
    )
    st.stop()


file_hash = hashlib.md5(pdf_bytes).hexdigest()

# Reset chat when a different PDF is selected.
if st.session_state.get("active_doc") != file_hash:
    st.session_state.active_doc = file_hash
    st.session_state.messages = []

if not groq_api_key:
    st.error(
        "Groq API key not found. Add GROQ_API_KEY to your .env file "
        "or enter it in the sidebar."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Process PDF and display Pages, Chunks and Top-K
# ---------------------------------------------------------------------------
with st.spinner("Processing college PDF..."):
    vector_store, n_pages, n_chunks = build_vector_store(pdf_bytes, file_hash)

top_k = TOP_K
llm = get_llm(groq_api_key, temperature)

page_col, chunk_col, topk_col = st.columns(3)

with page_col:
    st.markdown(
        f'<div class="stat-card"><div class="stat-number">{n_pages}</div>'
        '<div class="stat-label">PAGES</div></div>',
        unsafe_allow_html=True,
    )

with chunk_col:
    st.markdown(
        f'<div class="stat-card"><div class="stat-number">{n_chunks}</div>'
        '<div class="stat-label">CHUNKS</div></div>',
        unsafe_allow_html=True,
    )

with topk_col:
    st.markdown(
        f'<div class="stat-card"><div class="stat-number">{top_k}</div>'
        '<div class="stat-label">TOP-K</div></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    f'<div class="active-document">📎 Active document: <b>{pdf_name}</b></div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="try-box">Try: <i>“What is the admission process?”</i>, '
    '<i>“What courses does the college offer?”</i>, '
    '<i>“What is the fee structure?”</i></div>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Suggested questions (stacked like the reference image)
# ---------------------------------------------------------------------------
suggested_questions = [
    ("🎓  What is the admission process?", "What is the admission process?"),
    ("📘  What courses does the college offer?", "What courses does the college offer?"),
    ("₹  What is the fee structure?", "What is the fee structure?"),
]

for button_label, question_text in suggested_questions:
    if st.button(button_label, key=f"suggest_{question_text}"):
        st.session_state.pending_question = question_text
        st.rerun()


# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------
for message in st.session_state.messages:
    avatar = "🧑‍🎓" if message["role"] == "user" else "🎓"

    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

        if show_sources and message.get("sources"):
            source_html = "".join(
                f'<span class="src-chip">📄 Page {page}</span>'
                for page in message["sources"]
            )
            st.markdown(source_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Chat input and RAG response
# ---------------------------------------------------------------------------
typed_question = st.chat_input("Apna sawal yahan likho...")

question = st.session_state.pending_question or typed_question
st.session_state.pending_question = None

if question:
    question = question.strip()

    if question:
        history_text = format_history(st.session_state.messages)

        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(question)

        with st.chat_message("assistant", avatar="🎓"):
            try:
                with st.spinner("Searching college information..."):
                    results = vector_store.similarity_search_with_score(
                        question,
                        k=top_k,
                    )

                # Lower distance means a closer match.
                results = sorted(results, key=lambda item: item[1])
                docs = [document for document, _ in results]
                scores = [
                    round(100 / (1 + max(float(score), 0)), 1)
                    for _, score in results
                ]

                context = "\n\n".join(
                    f"[Passage {index} | Page "
                    f"{(document.metadata.get('page', 0) or 0) + 1}]\n"
                    f"{document.page_content}"
                    for index, document in enumerate(docs, 1)
                )

                prompt = PROMPT.format(
                    context=context,
                    history=history_text,
                    question=question,
                )

                def token_stream():
                    for chunk in llm.stream(prompt):
                        if chunk.content:
                            yield chunk.content

                answer = st.write_stream(token_stream())

                pages = (
                    [(docs[0].metadata.get("page", 0) or 0) + 1]
                    if docs else []
                )

                if show_sources and pages:
                    st.markdown(
                        f'<span class="src-chip">🏆 Best match • '
                        f'Page {pages[0]} • {scores[0]}%</span>',
                        unsafe_allow_html=True,
                    )

                    with st.expander("🔍 Top 3 retrieved passages (ranked)"):
                        for index, (document, score) in enumerate(
                            zip(docs, scores), 1
                        ):
                            page_no = (
                                document.metadata.get("page", 0) or 0
                            ) + 1
                            medal = (
                                "🥇" if index == 1
                                else "🥈" if index == 2
                                else "🥉"
                            )
                            st.markdown(
                                f"**{medal} Passage {index} • Page "
                                f"{page_no} • Match {score}%**"
                            )
                            st.caption(document.page_content)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": pages,
                    }
                )

            except Exception as error:
                st.error(f"Error: {error}")
