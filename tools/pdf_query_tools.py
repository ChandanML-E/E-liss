import os
import logging

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.agents import tool
from langchain_huggingface import HuggingFaceEmbeddings
from PyPDF2 import PdfReader
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

logger = logging.getLogger(__name__)

# Allowed base directories for PDF files and FAISS indices
_ALLOWED_PDF_DIR = os.path.abspath("tools/data")
_ALLOWED_DB_DIR = os.path.abspath("db")


def _safe_resolve(path: str, allowed_base: str) -> str:
    """Resolve *path* and ensure it stays within *allowed_base*."""
    resolved = os.path.abspath(path)
    if not resolved.startswith(allowed_base + os.sep) and resolved != allowed_base:
        raise ValueError(f"Path '{path}' is outside the allowed directory.")
    return resolved


@tool
def pdf_query_tool(query: str, pdf_path: str, db_path: str) -> str:
    """
    Returns a related answer from a specified PDF using semantic search based on the input query.
    Args:
        query (str): The user's query.
        pdf_path (str): Path to the target PDF file.
        db_path (str): Path to save or load the FAISS index.
    Returns:
        str: Resulting answer based on the query.
    """
    pdf_path = _safe_resolve(pdf_path, _ALLOWED_PDF_DIR)
    db_path = _safe_resolve(db_path, _ALLOWED_DB_DIR)

    embeddings_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    try:
        db = FAISS.load_local(
            db_path, embeddings_model, allow_dangerous_deserialization=True
        )
    except Exception:
        logger.info("FAISS index not found at %s, building from PDF.", db_path)
        reader = PdfReader(pdf_path)
        raw_text = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                raw_text += text

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=400,
        )
        texts = text_splitter.split_text(raw_text)
        db = FAISS.from_texts(texts, embeddings_model)
        db.save_local(db_path)

    retriever = db.as_retriever(k=4)
    result = retriever.invoke(query)
    return result

@tool
def constitution_query(query: str) -> str:
    """
    Returns a related answer from the Indian Constitution PDF using semantic search.
    """
    pdf_path = os.path.join(_ALLOWED_PDF_DIR, "constitution.pdf")
    db_path = os.path.join(_ALLOWED_DB_DIR, "faiss_index_constitution")
    return pdf_query_tool(query, pdf_path, db_path)


@tool
def laws_query(query: str) -> str:
    """
    Returns a related answer from the Bharatiya Nyaya Sanhita PDF using semantic search.
    """
    pdf_path = os.path.join(_ALLOWED_PDF_DIR, "BNS.pdf")
    db_path = os.path.join(_ALLOWED_DB_DIR, "faiss_index_bns")
    return pdf_query_tool(query, pdf_path, db_path)
