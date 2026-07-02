from langchain_core.messages import HumanMessage, AIMessage
import os
import re
from dotenv import dotenv_values
import streamlit as st
from agent import agent
import warnings
from typing import List
import requests
import json
import logging

logger = logging.getLogger(__name__)

# Load environment variables
try:
    ENVs = dotenv_values(".env")  # for dev env
    API_KEY = ENVs["API_KEY"]
except (KeyError, TypeError):
    ENVs = st.secrets  # for streamlit deployment
    API_KEY = ENVs["API_KEY"]

os.environ["API_KEY"] = ENVs['API_KEY']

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

# Regex for validating token symbols (alphanumeric, 1-20 chars)
TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9]{1,20}$")


def _validate_token(token: str) -> str:
    """Validate and sanitize a token symbol."""
    token = token.strip()
    if not TOKEN_PATTERN.match(token):
        raise ValueError("Invalid token symbol.")
    return token


def _api_request(endpoint: str, token: str) -> dict:
    """Send authenticated GET request to the crypto API."""
    token = _validate_token(token)
    url = f"https://api.fakecryptoapi.com/{endpoint}"
    headers = {"Authorization": f"Bearer {os.getenv('API_KEY')}"}
    params = {"token": token}
    try:
        response = requests.get(url, headers=headers, params=params, timeout=10)
        if response.status_code == 200:
            return response.json()
        return {"error": f"API returned status {response.status_code}."}
    except requests.RequestException:
        return {"error": "Failed to reach the API."}


def fetch_market_data(token: str):
    return _api_request("market_data", token)


def fetch_trading_advice(token: str):
    return _api_request("advice", token)


def fetch_historical_data(token: str):
    return _api_request("historical", token)


def fetch_risk_analysis(token: str):
    return _api_request("risk", token)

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
        return f"Market Data for {token}:\nPrice: {data['price']}\nVolume: {data['volume']}\nMarket Cap: {data['market_cap']}"
    elif parts[0] == "advice" and len(parts) > 1:
        token = parts[1]
        advice = fetch_trading_advice(token)
        if "error" in advice:
            return advice["error"]
        return f"Trading Advice for {token}:\n{advice['message']}"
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
        return f"Risk Analysis for {token}:\n{risk['details']}"
    else:
        return f"Unknown command: {command}. Type '/help' for a list of commands."

# Handle user input
if prompt := st.chat_input("What would you like to ask?"):
    # Display user message in chat container
    st.chat_message("user", avatar="💬").markdown(prompt)

    if prompt.startswith("/"):
        response_content = process_command(prompt[1:])
    else:
        st.chat_message("📈").markdown("Analyzing...")
        store.append(HumanMessage(content=prompt))
        try:
            response_content = agent(prompt)
        except Exception as e:
            logger.exception("Agent error processing query")
            response_content = "Sorry, I couldn't process your query due to an internal error. Please try again later."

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
