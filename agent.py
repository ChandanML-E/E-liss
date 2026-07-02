import logging
import warnings

from langchain_groq import ChatGroq
from langchain.agents import create_react_agent, AgentExecutor
from tools.react_prompt_template import get_prompt_template
from tools.pdf_query_tools import pdf_query_tool

logger = logging.getLogger(__name__)


def agent(query: str) -> str:
    """Execute a trading agent query and return the response.

    Args:
        query: The user's question or request.

    Returns:
        The agent's text response.

    Raises:
        RuntimeError: If the LLM fails to initialize or the agent cannot
            produce a result.
    """
    warnings.filterwarnings("ignore", category=FutureWarning)

    try:
        LLM = ChatGroq(model="llama3-8b-8192")
    except Exception as e:
        logger.error("Failed to initialize LLM: %s", e)
        raise RuntimeError(
            "Could not initialize the language model. "
            "Please verify that the GROQ_API_KEY is configured correctly."
        ) from e

    tools = [pdf_query_tool]
    prompt_template = get_prompt_template()

    try:
        trading_agent = create_react_agent(LLM, tools, prompt_template)
    except Exception as e:
        logger.error("Failed to create reactive agent: %s", e)
        raise RuntimeError("Could not create the trading agent.") from e

    agent_executor = AgentExecutor(
        agent=trading_agent, tools=tools, verbose=False, handle_parsing_errors=True
    )

    try:
        result = agent_executor.invoke({"input": query})
    except Exception as e:
        logger.error("Agent execution failed for query='%s': %s", query, e)
        raise RuntimeError(
            f"Agent failed to process the query: {e}"
        ) from e

    if "output" not in result:
        logger.error("Agent returned no 'output' key. Result keys: %s", list(result.keys()))
        raise RuntimeError("Agent did not produce a valid response.")

    return result["output"]
