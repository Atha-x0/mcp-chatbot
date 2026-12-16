from langchain_openai import ChatOpenAI
from chatbot.config import get_settings


def build_llm(model_name: str | None = None, api_key: str | None = None) -> ChatOpenAI:
    """Create the OpenRouter-backed ChatOpenAI client."""
    settings = get_settings()
    resolved_key = api_key if api_key is not None else settings.openrouter_api_key
    resolved_model = model_name or settings.model_name

    return ChatOpenAI(
        model=resolved_model,
        api_key=resolved_key or "missing-api-key",
        base_url="https://openrouter.ai/api/v1",
        temperature=0.3,
        max_retries=0,
        default_headers={
            "HTTP-Referer": "https://github.com/Atha-x0/mcp-chatbot",
            "X-Title": "MCP Chatbot",
        },
    )
