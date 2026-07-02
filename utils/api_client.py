import os
import requests


BASE_URL = "https://api.fakecryptoapi.com"


def fetch_api_data(endpoint: str, token: str, error_message: str = "Request failed.") -> dict:
    """Fetch data from the crypto API for a given endpoint and token.

    Args:
        endpoint: API endpoint path (e.g. "market_data", "advice").
        token: The crypto token symbol to query.
        error_message: Message returned on non-200 responses.

    Returns:
        Parsed JSON response or an error dict.
    """
    url = f"{BASE_URL}/{endpoint}?token={token}&apikey={os.getenv('API_KEY')}"
    response = requests.get(url)
    if response.status_code == 200:
        return response.json()
    return {"error": error_message}
