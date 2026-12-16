import os
import re
import requests
from langchain_community.tools import DuckDuckGoSearchRun
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("tools")

_search_runner = DuckDuckGoSearchRun(region="us-en")
_SYMBOL_RE = re.compile(r"[A-Z]{1,5}(\.[A-Z])?")


@mcp.tool()
def get_stock_price(symbol: str) -> dict:
    """Latest quote for a ticker such as AAPL or BRK.B."""
    cleaned = symbol.strip().upper()
    if not _SYMBOL_RE.fullmatch(cleaned):
        return {"error": "Invalid symbol"}

    api_key = os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()
    if not api_key:
        return {"error": "Stock service unavailable"}

    try:
        r = requests.get(
            "https://www.alphavantage.co/query",
            timeout=10,
            params={
                "function": "GLOBAL_QUOTE",
                "symbol": cleaned,
                "apikey": api_key,
            },
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return {"error": "Stock service unavailable"}


@mcp.tool()
def web_search(query: str) -> str:
    """Search the web for current information."""
    cleaned = query.strip()
    if not cleaned:
        return "Invalid search query."
    try:
        return _search_runner.run(cleaned)
    except Exception:
        return "Web search service unavailable."


if __name__ == "__main__":
    mcp.run()
