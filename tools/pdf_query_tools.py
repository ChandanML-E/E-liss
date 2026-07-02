import logging

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.agents import tool
from langchain_huggingface import HuggingFaceEmbeddings
from PyPDF2 import PdfReader
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

logger = logging.getLogger(__name__)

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
    llm = ChatGroq(model="llama3-8b-8192")
    embeddings_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    try:
        db = FAISS.load_local(
            db_path, embeddings_model, allow_dangerous_deserialization=True
        )
        logger.info("Loaded existing FAISS index from %s", db_path)
    except Exception as e:
        logger.warning(
            "Could not load FAISS index from '%s': %s. Building new index from PDF.",
            db_path, e
        )
        try:
            reader = PdfReader(pdf_path)
        except FileNotFoundError:
            error_msg = f"PDF file not found at path: {pdf_path}"
            logger.error(error_msg)
            return error_msg
        except Exception as pdf_err:
            error_msg = f"Failed to read PDF at '{pdf_path}': {pdf_err}"
            logger.error(error_msg)
            return error_msg

        raw_text = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                raw_text += text

        if not raw_text.strip():
            error_msg = f"No extractable text found in PDF: {pdf_path}"
            logger.error(error_msg)
            return error_msg

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=400,
        )
        texts = text_splitter.split_text(raw_text)
        db = FAISS.from_texts(texts, embeddings_model)
        try:
            db.save_local(db_path)
        except OSError as save_err:
            logger.warning("Could not save FAISS index to '%s': %s", db_path, save_err)

    retriever = db.as_retriever(k=4)
    result = retriever.invoke(query)
    return result

@tool
def constitution_query(query: str) -> str:
    """
    Returns a related answer from the Indian Constitution PDF using semantic search.
    """
    pdf_path = "tools/data/constitution.pdf"
    db_path = "db/faiss_index_constitution"
    try:
        return pdf_query_tool(query, pdf_path, db_path)
    except Exception as e:
        logger.error("constitution_query failed for query='%s': %s", query, e)
        return f"Error querying constitution document: {e}"

@tool
def laws_query(query: str) -> str:
    """
    Returns a related answer from the Bharatiya Nyaya Sanhita PDF using semantic search.
    """
    pdf_path = "tools/data/BNS.pdf"
    db_path = "db/faiss_index_bns"
    try:
        return pdf_query_tool(query, pdf_path, db_path)
    except Exception as e:
        logger.error("laws_query failed for query='%s': %s", query, e)
        return f"Error querying laws document: {e}"
