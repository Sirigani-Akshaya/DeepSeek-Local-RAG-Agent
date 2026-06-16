# backend/retriever.py

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

EMBED_MODEL       = os.getenv("EMBED_MODEL", "nomic-embed-text")
TOP_K             = int(os.getenv("TOP_K", 4))
VECTOR_STORE_PATH = os.path.join(os.path.dirname(__file__), "vector_store")


def load_vector_store():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    return FAISS.load_local(
        VECTOR_STORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )


def retrieve_relevant_chunks(question: str) -> list:
    vector_store = load_vector_store()
    results = vector_store.similarity_search(question, k=TOP_K)
    return [doc.page_content for doc in results]


def build_prompt(question: str, chunks: list) -> str:
    context = "\n\n".join(chunks)
    prompt = f"""You are a helpful assistant. Answer the question below using ONLY the context provided. If the answer is not in the context, say "I could not find the answer in the uploaded documents."

Context:
{context}

Question: {question}

Answer:"""
    return prompt


def answer_question(question: str) -> str:
    try:
        chunks = retrieve_relevant_chunks(question)
        if not chunks:
            return "No relevant content found in the documents."
        return build_prompt(question, chunks)
    except Exception as e:
        error_msg = str(e)
        if "No such file" in error_msg or "faiss" in error_msg.lower():
            return "ERROR_NO_STORE"
        return f"Retrieval error: {error_msg}"