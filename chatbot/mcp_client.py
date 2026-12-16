import os
import sys
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient

_SERVER_PATH = str(Path(__file__).resolve().parent.parent / "mcp_server" / "server.py")


async def load_tools():
    """Load tools from the local MCP stdio server."""
    client = MultiServerMCPClient(
        {
            "tools": {
                "command": sys.executable,
                "args": [_SERVER_PATH],
                "transport": "stdio",
                "env": {
                    "ALPHA_VANTAGE_API_KEY": os.getenv("ALPHA_VANTAGE_API_KEY", ""),
                },
            }
        }
    )
    return await client.get_tools()
