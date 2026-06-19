import streamlit as st
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# Load Ollama LLM
llm = ChatOllama(model="llama3.2:latest")

# Streamlit UI
st.title("RAG PDF Chat App")

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)

if uploaded_file:

    # Save uploaded PDF temporarily
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    # Load PDF
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # Create chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    st.success(
        f"Created {len(chunks)} chunks!"
    )

    # Create embeddings
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    # Store in ChromaDB
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    st.success(
        "Embeddings created and stored in ChromaDB!"
    )

    # User question
    question = st.text_input(
        "Ask a question about the PDF"
    )

    if question:

        # Retrieve relevant chunks
        results = vectorstore.similarity_search(
            question,
            k=3
        )

        # Combine retrieved chunks
        context = "\n\n".join(
            [doc.page_content for doc in results]
        )

        # Create prompt
        prompt = f"""
You are a helpful assistant.

Answer the question using only the context below.

Context:
{context}

Question:
{question}

Answer:
"""

        # Generate answer
        with st.spinner("Thinking..."):
            response = llm.invoke(prompt)

        # Display answer
        st.subheader("Answer")
        st.write(response.content)

        # Optional: Show retrieved chunks
        with st.expander("View Retrieved Chunks"):
            for i, doc in enumerate(results):
                st.write(f"### Chunk {i+1}")
                st.write(doc.page_content[:1000])