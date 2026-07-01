# RAG PDF & Image Chat 🧠

A local Retrieval-Augmented Generation (RAG) chatbot built with **LangChain**, **Streamlit**, and **Google Gemini**.  
Upload PDFs and images, ask questions, and get answers grounded in your documents.

## 🌐 Live Demo

Deploy your own in minutes → [Streamlit Community Cloud](https://share.streamlit.io)

## Features

- 📄 **PDF support** — Extract and index text from PDF documents
- 🖼️ **Image support** — Upload PNG/JPG images; Gemini Vision analyses them automatically
- 💬 **Chat interface** — Ask questions across all uploaded files
- 📚 **Source attribution** — See which document (PDF or image) each answer came from
- ☁️ **Cloud-ready** — Deploy to Streamlit Community Cloud with a free public URL

## Tech Stack

| Component | Technology |
|-----------|-----------|
| UI | Streamlit |
| LLM (text + vision) | Google Gemini 1.5 Flash |
| Embeddings | Google `embedding-001` |
| Vector store | ChromaDB |
| Orchestration | LangChain |

## Prerequisites

1. **Python 3.11+**
2. A free **Google Gemini API key** → [Get one here](https://aistudio.google.com/apikey)

## Local Setup

```bash
# Clone the repository
git clone https://gitlab.com/snehasoma17/rag-pdf-chat.git
cd rag-pdf-chat

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
# or: source .venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

Add your API key to `.streamlit/secrets.toml`:

```toml
GOOGLE_API_KEY = "your-gemini-api-key-here"
```

## Run Locally

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

## ☁️ Deploy to Streamlit Community Cloud (Free Public URL)

1. **Push your code** to GitHub or GitLab (make sure `secrets.toml` is **not** committed)

2. **Go to** [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub/GitLab

3. **Click "New app"** → select your repo and set:
   - **Main file path**: `app.py`
   - **Branch**: `main`

4. **Add your secret**:
   - Go to **Advanced settings → Secrets**
   - Paste:
     ```toml
     GOOGLE_API_KEY = "your-gemini-api-key-here"
     ```

5. **Click "Deploy"** — your app gets a permanent URL like:
   ```
   https://your-app-name.streamlit.app
   ```

## Usage

1. **Upload** one or more PDFs and/or images using the sidebar uploader.
2. Click **⚙️ Process Documents** — each file is parsed and indexed into ChromaDB.
3. **Ask questions** in the chat input at the bottom.
4. Expand **📚 Retrieved Sources** under each answer to see which file it came from.
5. Click **🗑️ Clear Database** to start fresh.

## Project Structure

```
rag-pdf-chat/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── .streamlit/
│   └── secrets.toml          # Local secrets (git-ignored!)
├── .gitlab-ci.yml            # GitLab CI/CD pipeline
├── tests/
│   └── test_app.py           # Unit tests
└── chroma_db/                # ChromaDB vector store (auto-created, git-ignored)
```

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

## CI/CD

The GitLab pipeline runs automatically on every push:
- **lint** — `ruff check`
- **format-check** — `ruff format --check`
- **test** — `pytest tests/`

## Based On

Inspired by the [Doc-Sage tutorial](https://dev.to/ngonidzashe/doc-sage-create-a-smart-rag-app-with-langchain-and-streamlit-4lin) by Ngonidzashe Nzenze.
