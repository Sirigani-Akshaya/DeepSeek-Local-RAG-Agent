# backend/ingest.py

import os
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

EMBED_MODEL   = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))

VECTOR_STORE_PATH = os.path.join(os.path.dirname(__file__), "vector_store")


def extract_text_from_pdf(file_path: str) -> str:
    """Extract all text from a PDF file using PyMuPDF."""
    doc = fitz.open(file_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    doc.close()
    return full_text


def extract_text_from_txt(file_path: str) -> str:
    """Extract all text from a plain text file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def extract_text_from_docx(file_path: str) -> str:
    """Extract all text from a Word DOCX file."""
    doc = DocxDocument(file_path)
    full_text = ""
    for paragraph in doc.paragraphs:
        full_text += paragraph.text + "\n"
    return full_text


def extract_text(file_path: str) -> str:
    """Auto-detect file type and extract text."""
    if file_path.endswith(".pdf"):
        return extract_text_from_pdf(file_path)
    elif file_path.endswith(".txt"):
        return extract_text_from_txt(file_path)
    elif file_path.endswith(".docx"):
        return extract_text_from_docx(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")


def split_text(text: str) -> list:
    """Split text into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_text(text)


def build_vector_store(file_path: str) -> str:
    """
    Full pipeline:
    file → extract text → split → embed → save to FAISS
    """
    print(f"📄 Reading file: {file_path}")
    text = extract_text(file_path)

    if not text.strip():
        return "Error: No text found in the document."

    print(f"✂️  Splitting into chunks...")
    chunks = split_text(text)
    print(f"✅ Created {len(chunks)} chunks")

    print(f"🧠 Generating embeddings (this may take a minute)...")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    print(f"💾 Saving to FAISS vector store...")
    vector_store = FAISS.from_texts(chunks, embeddings)
    vector_store.save_local(VECTOR_STORE_PATH)

    return f"✅ Done! {len(chunks)} chunks stored in vector database."