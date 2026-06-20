import streamlit as st
import tempfile
import pymupdf4llm

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

# -----------------------------------
# Page Configuration
# -----------------------------------
st.set_page_config(
    page_title="Local RAG PDF Chat",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Local RAG PDF Chat")

# -----------------------------------
# Session State
# -----------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------------
# Load Ollama Models
# -----------------------------------
llm = ChatOllama(
    model="llama3.2:latest",
    temperature=0
)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# -----------------------------------
# Upload PDF
# -----------------------------------
uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:

    try:

        # Save PDF temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp_file:

            tmp_file.write(
                uploaded_file.read()
            )

            pdf_path = tmp_file.name

        # -----------------------------------
        # Extract Text
        # -----------------------------------
        markdown_text = pymupdf4llm.to_markdown(
            pdf_path
        )

        st.success(
            "PDF extracted successfully!"
        )

        # -----------------------------------
        # Chunking
        # -----------------------------------
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=100
        )

        chunks = splitter.split_text(
            markdown_text
        )

        st.info(
            f"Created {len(chunks)} chunks"
        )

        # -----------------------------------
        # Embeddings + Chroma
        # -----------------------------------
        vectorstore = Chroma.from_texts(
            texts=chunks,
            embedding=embeddings,
            persist_directory="./chroma_db"
        )

        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 4}
        )

        st.success(
            "Embeddings stored in ChromaDB"
        )

        # -----------------------------------
        # Display Chat History
        # -----------------------------------
        for message in st.session_state.messages:

            with st.chat_message(
                message["role"]
            ):
                st.markdown(
                    message["content"]
                )

        # -----------------------------------
        # Question Input
        # -----------------------------------
        question = st.chat_input(
            "Ask something about the document..."
        )

        if question:

            # Show user message
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": question
                }
            )

            with st.chat_message("user"):
                st.markdown(question)

            # -----------------------------------
            # Retrieve Relevant Chunks
            # -----------------------------------
            docs = retriever.invoke(
                question
            )

            context = "\n\n".join(
                [
                    doc.page_content
                    for doc in docs
                ]
            )

            # -----------------------------------
            # Prompt
            # -----------------------------------
            prompt = f"""
You are a document assistant.

Answer ONLY from the provided context.

If the answer is not available,
reply:

'I could not find this information in the uploaded document.'

Context:
{context}

Question:
{question}

Answer:
"""

            # -----------------------------------
            # Generate Answer
            # -----------------------------------
            with st.spinner(
                "Thinking..."
            ):

                response = llm.invoke(
                    prompt
                )

                answer = response.content

            # Save assistant message
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

            # Display assistant response
            with st.chat_message(
                "assistant"
            ):
                st.markdown(answer)

            # -----------------------------------
            # Sources
            # -----------------------------------
            with st.expander(
                "📚 Retrieved Sources"
            ):

                for i, doc in enumerate(
                    docs,
                    start=1
                ):

                    st.markdown(
                        f"### Source {i}"
                    )

                    st.write(
                        doc.page_content[:1000]
                    )

    except Exception as e:

        st.error(
            f"Error: {str(e)}"
        )