# RAG PDF & Image Chat 🧠

A local Retrieval-Augmented Generation (RAG) chatbot built with **LangChain**, **Streamlit**, and **Ollama**.  
Upload PDFs and images, ask questions, and get answers grounded in your documents.

## Features

- 📄 **PDF support** — Extract and index text from PDF documents
- 🖼️ **Image support** — Upload PNG/JPG images; LLaVA analyses them automatically
- 💬 **Chat interface** — Ask questions across all uploaded files
- 📚 **Source attribution** — See which document (PDF or image) each answer came from
- 🔒 **Fully local** — No data leaves your machine; everything runs via Ollama

## Tech Stack

| Component | Technology |
|-----------|-----------|
| UI | Streamlit |
| LLM (text) | Ollama → `llama3.2:latest` |
| LLM (images) | Ollama → `llava:latest` |
| Embeddings | Ollama → `nomic-embed-text` |
| Vector store | ChromaDB |
| Orchestration | LangChain |

## Prerequisites

1. **Python 3.11+**
2. **Ollama** installed and running locally  
   Pull the required models:
   ```bash
   ollama pull llama3.2:latest
   ollama pull llava:latest
   ollama pull nomic-embed-text
   ```

## Setup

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

## Run

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

## Usage

1. **Upload** one or more PDFs and/or images using the sidebar uploader.
2. Click **⚙️ Process Documents** — each file is parsed and indexed into ChromaDB.
3. **Ask questions** in the chat input at the bottom.
4. Expand **📚 Retrieved Sources** under each answer to see which file it came from.
5. Click **🗑️ Clear Database** to start fresh.

## Project Structure

```
rag-pdf-chat/
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
├── .gitlab-ci.yml       # GitLab CI/CD pipeline
├── tests/
│   └── test_app.py      # Unit tests
└── chroma_db/           # ChromaDB vector store (auto-created, git-ignored)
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
