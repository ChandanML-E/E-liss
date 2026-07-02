from langchain_groq import ChatGroq


MODEL_NAME = "llama3-8b-8192"

_llm_instance = None


def get_llm() -> ChatGroq:
    """Return a shared ChatGroq LLM instance (created once, reused)."""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = ChatGroq(model=MODEL_NAME)
    return _llm_instance
