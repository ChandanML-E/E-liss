from langchain_core.messages import HumanMessage, AIMessage
import os
import logging
from dotenv import dotenv_values
import streamlit as st
from agent import agent
import warnings
from typing import List
import requests
import json

logger = logging.getLogger(__name__)

# Load environment variables
try:
    ENVs = dotenv_values(".env")  # for dev env
    if not ENVs or "API_KEY" not in ENVs:
        raise KeyError("API_KEY not found in .env file")
    API_KEY = ENVs["API_KEY"]
except (KeyError, FileNotFoundError) as e:
    logger.info("Falling back to Streamlit secrets: %s", e)
    try:
        ENVs = st.secrets  # for streamlit deployment
        API_KEY = ENVs["API_KEY"]
    except (KeyError, FileNotFoundError) as inner_e:
        raise RuntimeError(
            "API_KEY not found in .env or Streamlit secrets. "
            "Please configure API_KEY before running the app."
        ) from inner_e

os.environ["API_KEY"] = API_KEY

# Configure the Streamlit app
st.set_page_config(
    page_title="E-liss Trading Assistant",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.title("E-liss Trading AI 📈")
st.markdown(
    """
    #### Welcome to E-liss Trading AI, your crypto trading assistant!
    #### I can help analyze the market, suggest strategies, and answer your questions about Solana chain trading.
    > Note: This AI is currently tailored for trading on the Solana blockchain.
    """
)

# Initialize session state
if "store" not in st.session_state:
    st.session_state.store = []

store = st.session_state.store

# Display chat history
for message in store:
    if message.type == "ai":
        avatar = "📈"
    else:
        avatar = "💬"
    with st.chat_message(message.type, avatar=avatar):
        st.markdown(message.content)

# Function to fetch market data
def fetch_market_data(token: str):
    url = f"https://api.fakecryptoapi.com/market_data?token={token}&apikey={os.getenv('API_KEY')}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.Timeout:
        logger.warning("Timeout fetching market data for token=%s", token)
        return {"error": "Request timed out while fetching market data."}
    except requests.exceptions.ConnectionError as e:
        logger.error("Connection error fetching market data: %s", e)
        return {"error": "Could not connect to market data service."}
    except requests.exceptions.HTTPError as e:
        logger.error("HTTP error fetching market data: %s", e)
        return {"error": f"Failed to fetch market data (HTTP {e.response.status_code})."}
    except requests.exceptions.RequestException as e:
        logger.error("Unexpected request error fetching market data: %s", e)
        return {"error": "An unexpected error occurred while fetching market data."}

# Function to fetch trading advice
def fetch_trading_advice(token: str):
    url = f"https://api.fakecryptoapi.com/advice?token={token}&apikey={os.getenv('API_KEY')}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.Timeout:
        logger.warning("Timeout fetching trading advice for token=%s", token)
        return {"error": "Request timed out while fetching trading advice."}
    except requests.exceptions.ConnectionError as e:
        logger.error("Connection error fetching trading advice: %s", e)
        return {"error": "Could not connect to trading advice service."}
    except requests.exceptions.HTTPError as e:
        logger.error("HTTP error fetching trading advice: %s", e)
        return {"error": f"Failed to fetch trading advice (HTTP {e.response.status_code})."}
    except requests.exceptions.RequestException as e:
        logger.error("Unexpected request error fetching trading advice: %s", e)
        return {"error": "An unexpected error occurred while fetching trading advice."}

# Function to fetch historical data
def fetch_historical_data(token: str):
    url = f"https://api.fakecryptoapi.com/historical?token={token}&apikey={os.getenv('API_KEY')}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.Timeout:
        logger.warning("Timeout fetching historical data for token=%s", token)
        return {"error": "Request timed out while fetching historical data."}
    except requests.exceptions.ConnectionError as e:
        logger.error("Connection error fetching historical data: %s", e)
        return {"error": "Could not connect to historical data service."}
    except requests.exceptions.HTTPError as e:
        logger.error("HTTP error fetching historical data: %s", e)
        return {"error": f"Failed to fetch historical data (HTTP {e.response.status_code})."}
    except requests.exceptions.RequestException as e:
        logger.error("Unexpected request error fetching historical data: %s", e)
        return {"error": "An unexpected error occurred while fetching historical data."}

# Function to fetch risk analysis
def fetch_risk_analysis(token: str):
    url = f"https://api.fakecryptoapi.com/risk?token={token}&apikey={os.getenv('API_KEY')}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.Timeout:
        logger.warning("Timeout fetching risk analysis for token=%s", token)
        return {"error": "Request timed out while fetching risk analysis."}
    except requests.exceptions.ConnectionError as e:
        logger.error("Connection error fetching risk analysis: %s", e)
        return {"error": "Could not connect to risk analysis service."}
    except requests.exceptions.HTTPError as e:
        logger.error("HTTP error fetching risk analysis: %s", e)
        return {"error": f"Failed to fetch risk analysis (HTTP {e.response.status_code})."}
    except requests.exceptions.RequestException as e:
        logger.error("Unexpected request error fetching risk analysis: %s", e)
        return {"error": "An unexpected error occurred while fetching risk analysis."}

# Define commands
COMMANDS = {
    "help": "Displays the list of commands.",
    "market [token]": "Fetches market data for the specified token.",
    "advice [token]": "Provides trading advice for the specified token.",
    "history [token]": "Fetches historical data for the specified token.",
    "risk [token]": "Provides risk analysis for the specified token.",
    "greet": "Sends a friendly greeting.",
    "info": "Provides information about this assistant.",
}

def process_command(command: str) -> str:
    command = command.strip().lower()
    parts = command.split()
    if not parts:
        return "Empty command. Type '/help' for a list of commands."
    try:
        if parts[0] == "help":
            return "Available commands:\n" + "\n".join([f"/{cmd}: {desc}" for cmd, desc in COMMANDS.items()])
        elif parts[0] == "greet":
            return "Hello! I'm here to assist you with your trading needs. 😊"
        elif parts[0] == "info":
            return "I'm E-liss AI, a trading assistant specializing in Solana blockchain trading."
        elif parts[0] == "market" and len(parts) > 1:
            token = parts[1]
            data = fetch_market_data(token)
            if "error" in data:
                return data["error"]
            return (
                f"Market Data for {token}:\n"
                f"Price: {data.get('price', 'N/A')}\n"
                f"Volume: {data.get('volume', 'N/A')}\n"
                f"Market Cap: {data.get('market_cap', 'N/A')}"
            )
        elif parts[0] == "advice" and len(parts) > 1:
            token = parts[1]
            advice = fetch_trading_advice(token)
            if "error" in advice:
                return advice["error"]
            return f"Trading Advice for {token}:\n{advice.get('message', 'No advice available.')}"
        elif parts[0] == "history" and len(parts) > 1:
            token = parts[1]
            history = fetch_historical_data(token)
            if "error" in history:
                return history["error"]
            return f"Historical Data for {token}:\n{json.dumps(history, indent=2)}"
        elif parts[0] == "risk" and len(parts) > 1:
            token = parts[1]
            risk = fetch_risk_analysis(token)
            if "error" in risk:
                return risk["error"]
            return f"Risk Analysis for {token}:\n{risk.get('details', 'No details available.')}"
        else:
            return f"Unknown command: {command}. Type '/help' for a list of commands."
    except Exception as e:
        logger.error("Error processing command '%s': %s", command, e)
        return f"An error occurred while processing your command. Please try again."

# Handle user input
if prompt := st.chat_input("What would you like to ask?"):
    # Display user message in chat container
    st.chat_message("user", avatar="💬").markdown(prompt)

    if prompt.startswith("/"):
        store.append(HumanMessage(content=prompt))
        response_content = process_command(prompt[1:])
    else:
        st.chat_message("📈").markdown("Analyzing...")
        store.append(HumanMessage(content=prompt))
        try:
            response_content = agent(prompt)
        except Exception as e:
            logger.error("Agent execution failed for query '%s': %s", prompt, e, exc_info=True)
            response_content = f"Sorry, I couldn't process your query due to an error: {str(e)}"

    response = AIMessage(content=response_content)
    store.append(response)

    # Display assistant response in chat container
    st.chat_message("assistant", avatar="📈").markdown(response.content)

# Add a footer
st.markdown(
    """
    ---
    Powered by E-liss AI | Built with Streamlit and LangChain.
    """
)
