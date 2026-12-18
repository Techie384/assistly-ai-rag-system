"""Application configuration and environment settings for Assistly."""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Central configuration loaded from environment variables."""

    app_name: str = "Assistly"
    secret_key: str = os.getenv("ASSISTLY_SECRET_KEY", "assistly-dev-secret-change-in-production-9f4c2a")
    default_api_key: str = os.getenv("ASSISTLY_CLIENT_API_KEY", "ast_live_assistly_demo_key_2026")
    llm_provider: str = os.getenv("ASSISTLY_LLM_PROVIDER", "gemini").lower()
    llm_api_key: str = os.getenv("ASSISTLY_LLM_API_KEY", "") or os.getenv("GEMINI_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
    gemini_model: str = os.getenv("ASSISTLY_GEMINI_MODEL", "gemini-2.5-flash")
    openai_model: str = os.getenv("ASSISTLY_OPENAI_MODEL", "gpt-4o-mini")
    demo_email: str = os.getenv("ASSISTLY_DEMO_EMAIL", "admin@assistly.ai")
    demo_password: str = os.getenv("ASSISTLY_DEMO_PASSWORD", "assistly2026")
    chunk_size: int = int(os.getenv("ASSISTLY_CHUNK_SIZE", "420"))
    chunk_overlap: int = int(os.getenv("ASSISTLY_CHUNK_OVERLAP", "70"))
    top_k: int = int(os.getenv("ASSISTLY_TOP_K", "4"))
    relevance_threshold: float = float(os.getenv("ASSISTLY_RELEVANCE_THRESHOLD", "0.22"))
    host: str = os.getenv("ASSISTLY_HOST", "127.0.0.1")
    port: int = int(os.getenv("ASSISTLY_PORT", "8000"))


settings = Settings()
