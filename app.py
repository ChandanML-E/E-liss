from langchain_core.messages import HumanMessage, AIMessage
import os
from dotenv import dotenv_values
import streamlit as st
from agent import agent
import json

from utils.api_client import fetch_api_data

# Load environment variables
try:
    ENVs = dotenv_values(".env")  # for dev env
    API_KEY = ENVs["API_KEY"]
except:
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

# Map command names to (endpoint, error_message, formatter)
TOKEN_COMMANDS = {
    "market": (
        "market_data",
        "Failed to fetch market data.",
        lambda token, data: (
            f"Market Data for {token}:\n"
            f"Price: {data['price']}\nVolume: {data['volume']}\nMarket Cap: {data['market_cap']}"
        ),
    ),
    "advice": (
        "advice",
        "Failed to fetch trading advice.",
        lambda token, data: f"Trading Advice for {token}:\n{data['message']}",
    ),
    "history": (
        "historical",
        "Failed to fetch historical data.",
        lambda token, data: f"Historical Data for {token}:\n{json.dumps(data, indent=2)}",
    ),
    "risk": (
        "risk",
        "Failed to fetch risk analysis.",
        lambda token, data: f"Risk Analysis for {token}:\n{data['details']}",
    ),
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
    elif parts[0] in TOKEN_COMMANDS and len(parts) > 1:
        token = parts[1]
        endpoint, error_msg, formatter = TOKEN_COMMANDS[parts[0]]
        data = fetch_api_data(endpoint, token, error_msg)
        if "error" in data:
            return data["error"]
        return formatter(token, data)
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
