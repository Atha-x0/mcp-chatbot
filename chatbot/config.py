import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    model_name: str
    alpha_vantage_api_key: str
    database_url: str
    database_path: str
    daily_limit_per_user: int


def get_settings() -> Settings:
    """Load application settings from environment variables."""
    load_dotenv()
    raw_limit = os.getenv("DAILY_LIMIT_PER_USER", "20").strip()
    try:
        daily_limit = max(1, int(raw_limit))
    except ValueError:
        daily_limit = 20

    return Settings(
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or "",
        model_name=os.getenv("MODEL_NAME", "openai/gpt-4o-mini").strip() or "openai/gpt-4o-mini",
        alpha_vantage_api_key=os.getenv("ALPHA_VANTAGE_API_KEY", "").strip(),
        database_url=os.getenv("DATABASE_URL", "").strip(),
        database_path=os.getenv("DATABASE_PATH", "chatbot.db").strip() or "chatbot.db",
        daily_limit_per_user=daily_limit,
    )
