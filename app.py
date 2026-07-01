"""
RAG PDF & Image Chat - Ask questions about your documents and images.
Uses LangChain + Google Gemini + ChromaDB + Streamlit.
"""

import base64
import os
import tempfile

import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ─────────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG PDF & Image Chat",
    page_icon="🧠",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .stApp { background-color: #0f1117; }
    .source-box {
        background: #1e1e2e;
        border-left: 4px solid #7c3aed;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.85rem;
    }
    .badge-pdf  { background:#1e40af; color:#fff; border-radius:4px; padding:2px 8px; font-size:0.75rem; }
    .badge-img  { background:#065f46; color:#fff; border-radius:4px; padding:2px 8px; font-size:0.75rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

# ─────────────────────────────────────────────────────────────────
# API Key & Models
# ─────────────────────────────────────────────────────────────────
GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY", os.environ.get("GOOGLE_API_KEY", ""))

if not GOOGLE_API_KEY:
    st.error(
        "🔑 **Google API Key not found.**\n\n"
        "- **Local**: Add `GOOGLE_API_KEY = '...'` to `.streamlit/secrets.toml`\n"
        "- **Deployed**: Add it in the Streamlit Cloud app settings under *Secrets*."
    )
    st.stop()

CHAT_MODEL = "gemini-1.5-flash"
EMBED_MODEL = "models/embedding-001"
CHROMA_DIR = "./chroma_db"

embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBED_MODEL,
    google_api_key=GOOGLE_API_KEY,
)
llm = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,
    temperature=0,
    google_api_key=GOOGLE_API_KEY,
)
llm_vision = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,  # gemini-1.5-flash is natively multimodal
    temperature=0,
    google_api_key=GOOGLE_API_KEY,
)


# ─────────────────────────────────────────────────────────────────
# Helper: Describe an image using Gemini Vision
# ─────────────────────────────────────────────────────────────────
def describe_image(image_bytes: bytes) -> str:
    """Send image to Gemini Vision and get a detailed textual description."""
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    prompt = (
        "You are an expert image analyst. Describe everything you see in this image "
        "in thorough detail — text, charts, diagrams, objects, colours, and any "
        "data or information visible. Provide enough detail so a person who cannot "
        "see the image can answer questions about it."
    )
    response = llm_vision.invoke(
        [
            {
                "type": "human",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                    },
                ],
            }
        ]
    )
    return response.content


# ─────────────────────────────────────────────────────────────────
# Helper: Process PDF
# ─────────────────────────────────────────────────────────────────
def process_pdf(file_bytes: bytes, filename: str) -> list:
    """Extract text from PDF and return chunked Documents."""
    import pymupdf4llm

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        markdown_text = pymupdf4llm.to_markdown(tmp_path)
    finally:
        os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    chunks = splitter.split_text(markdown_text)

    return [
        Document(
            page_content=chunk,
            metadata={"source": filename, "type": "pdf"},
        )
        for chunk in chunks
    ]


# ─────────────────────────────────────────────────────────────────
# Helper: Process Image
# ─────────────────────────────────────────────────────────────────
def process_image(file_bytes: bytes, filename: str) -> list:
    """Describe image via Gemini Vision and return as Documents."""
    with st.spinner(f"🔍 Analysing image `{filename}` with Gemini Vision…"):
        description = describe_image(file_bytes)

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    chunks = splitter.split_text(description)

    return [
        Document(
            page_content=chunk,
            metadata={"source": filename, "type": "image"},
        )
        for chunk in chunks
    ]


# ─────────────────────────────────────────────────────────────────
# Helper: Load or create Vectorstore
# ─────────────────────────────────────────────────────────────────
def get_vectorstore() -> Chroma:
    if st.session_state.vectorstore is None:
        st.session_state.vectorstore = Chroma(
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        )
    return st.session_state.vectorstore


# ─────────────────────────────────────────────────────────────────
# UI — Sidebar
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 RAG Chat")
    st.markdown("Upload **PDFs** and/or **images**, process them, then ask questions.")
    st.markdown("---")

    uploaded_files = st.file_uploader(
        "Upload files",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    process_btn = st.button("⚙️ Process Documents", use_container_width=True)
    clear_btn = st.button("🗑️ Clear Database", use_container_width=True)

    if st.session_state.processed_files:
        st.markdown("### ✅ Processed Files")
        for f in st.session_state.processed_files:
            badge = "badge-pdf" if f["type"] == "pdf" else "badge-img"
            label = "PDF" if f["type"] == "pdf" else "IMG"
            st.markdown(
                f'<span class="{badge}">{label}</span>&nbsp;{f["name"]}',
                unsafe_allow_html=True,
            )

# ─────────────────────────────────────────────────────────────────
# Clear database
# ─────────────────────────────────────────────────────────────────
if clear_btn:
    import shutil

    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
    st.session_state.vectorstore = None
    st.session_state.processed_files = []
    st.session_state.messages = []
    st.success("Database cleared!")
    st.rerun()

# ─────────────────────────────────────────────────────────────────
# Process uploaded files
# ─────────────────────────────────────────────────────────────────
if process_btn:
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one file first.")
    else:
        vs = get_vectorstore()
        all_docs = []
        already_processed = {f["name"] for f in st.session_state.processed_files}

        for uploaded_file in uploaded_files:
            if uploaded_file.name in already_processed:
                st.sidebar.info(f"`{uploaded_file.name}` already processed — skipping.")
                continue

            file_bytes = uploaded_file.read()
            ext = uploaded_file.name.rsplit(".", 1)[-1].lower()

            if ext == "pdf":
                with st.spinner(f"📄 Processing PDF `{uploaded_file.name}`…"):
                    docs = process_pdf(file_bytes, uploaded_file.name)
                file_type = "pdf"
            else:
                docs = process_image(file_bytes, uploaded_file.name)
                file_type = "image"

            all_docs.extend(docs)
            st.session_state.processed_files.append(
                {"name": uploaded_file.name, "type": file_type}
            )

        if all_docs:
            with st.spinner("💾 Indexing into ChromaDB…"):
                vs.add_documents(all_docs)
            st.sidebar.success(
                f"✅ Indexed {len(all_docs)} chunks from {len(uploaded_files)} file(s)!"
            )
        st.rerun()

# ─────────────────────────────────────────────────────────────────
# Main Chat Interface
# ─────────────────────────────────────────────────────────────────
st.title("🧠 RAG PDF & Image Chat")
st.caption("Powered by LangChain · Google Gemini · ChromaDB · Streamlit")

if not st.session_state.processed_files:
    st.info(
        "👈 **Upload files in the sidebar and click 'Process Documents'** to get started.\n\n"
        "Supported types: **PDF**, **PNG**, **JPG**, **JPEG**"
    )
else:
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    question = st.chat_input("Ask a question about your documents or images…")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        vs = get_vectorstore()
        retriever = vs.as_retriever(search_kwargs={"k": 5})

        with st.spinner("🔎 Retrieving relevant context…"):
            docs = retriever.invoke(question)

        context = "\n\n".join(doc.page_content for doc in docs)

        prompt = f"""You are a helpful document assistant.
Answer the question using ONLY the context provided below.
If the answer is not in the context, say:
"I could not find this information in the uploaded documents or images."

Context:
{context}

Question:
{question}

Answer:"""

        with st.spinner("🤖 Generating answer…"):
            response = llm.invoke(prompt)
            answer = response.content

        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)

        # Show sources
        with st.expander("📚 Retrieved Sources"):
            for i, doc in enumerate(docs, 1):
                src = doc.metadata.get("source", "unknown")
                typ = doc.metadata.get("type", "unknown")
                badge_class = "badge-pdf" if typ == "pdf" else "badge-img"
                badge_label = "PDF" if typ == "pdf" else "IMAGE"
                st.markdown(
                    f'<div class="source-box">'
                    f'<b>Source {i}</b>&nbsp;<span class="{badge_class}">{badge_label}</span>'
                    f"&nbsp;<code>{src}</code>"
                    f"<br/><br/>{doc.page_content[:600]}…"
                    f"</div>",
                    unsafe_allow_html=True,
                )
