"""
Basic unit tests for the RAG PDF & Image Chat application.
Tests core utility logic that does NOT require a running Ollama server.
"""

import base64

import pytest
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ─────────────────────────────────────────────────────────────────
# Text Splitter tests
# ─────────────────────────────────────────────────────────────────
class TestTextSplitter:
    def setup_method(self):
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)

    def test_splits_long_text_into_chunks(self):
        long_text = "This is a sentence. " * 50  # ~1000 chars
        chunks = self.splitter.split_text(long_text)
        assert len(chunks) > 1, "Long text should be split into multiple chunks"

    def test_short_text_is_single_chunk(self):
        short_text = "Hello world."
        chunks = self.splitter.split_text(short_text)
        assert len(chunks) == 1, "Short text should be a single chunk"

    def test_chunks_not_empty(self):
        text = "Python is a versatile programming language used in many domains."
        chunks = self.splitter.split_text(text)
        for chunk in chunks:
            assert chunk.strip() != "", "No chunk should be empty"


# ─────────────────────────────────────────────────────────────────
# Document metadata tests
# ─────────────────────────────────────────────────────────────────
class TestDocumentMetadata:
    def test_pdf_document_metadata(self):
        doc = Document(
            page_content="Sample PDF content",
            metadata={"source": "test.pdf", "type": "pdf"},
        )
        assert doc.metadata["type"] == "pdf"
        assert doc.metadata["source"] == "test.pdf"
        assert doc.page_content == "Sample PDF content"

    def test_image_document_metadata(self):
        doc = Document(
            page_content="A description of an image",
            metadata={"source": "photo.png", "type": "image"},
        )
        assert doc.metadata["type"] == "image"
        assert doc.metadata["source"] == "photo.png"

    def test_document_list_creation(self):
        chunks = ["chunk one", "chunk two", "chunk three"]
        filename = "report.pdf"
        docs = [
            Document(
                page_content=chunk,
                metadata={"source": filename, "type": "pdf"},
            )
            for chunk in chunks
        ]
        assert len(docs) == 3
        assert all(d.metadata["source"] == filename for d in docs)
        assert all(d.metadata["type"] == "pdf" for d in docs)


# ─────────────────────────────────────────────────────────────────
# Base64 encoding tests (used for image processing)
# ─────────────────────────────────────────────────────────────────
class TestBase64Encoding:
    def test_encode_decode_roundtrip(self):
        sample_bytes = b"fake image data 1234"
        encoded = base64.b64encode(sample_bytes).decode("utf-8")
        decoded = base64.b64decode(encoded)
        assert decoded == sample_bytes

    def test_encoded_is_string(self):
        data = b"some bytes"
        encoded = base64.b64encode(data).decode("utf-8")
        assert isinstance(encoded, str)


# ─────────────────────────────────────────────────────────────────
# File extension detection tests
# ─────────────────────────────────────────────────────────────────
class TestFileExtension:
    @pytest.mark.parametrize(
        "filename, expected_ext",
        [
            ("report.pdf", "pdf"),
            ("photo.png", "png"),
            ("snapshot.jpg", "jpg"),
            ("capture.jpeg", "jpeg"),
        ],
    )
    def test_extension_extraction(self, filename, expected_ext):
        ext = filename.rsplit(".", 1)[-1].lower()
        assert ext == expected_ext

    @pytest.mark.parametrize("filename", ["report.pdf"])
    def test_pdf_detected_as_pdf(self, filename):
        ext = filename.rsplit(".", 1)[-1].lower()
        assert ext == "pdf"

    @pytest.mark.parametrize("filename", ["photo.png", "img.jpg", "snap.jpeg"])
    def test_image_extensions(self, filename):
        ext = filename.rsplit(".", 1)[-1].lower()
        assert ext in ("png", "jpg", "jpeg")
