"""
RNP Configuration — Centralized settings via environment variables.

Usage:
    Set env vars or create a .env file in the project root:

        OPENAI_API_KEY=sk-...
        ANTHROPIC_API_KEY=sk-ant-...
        GOOGLE_API_KEY=AI...
        DATABASE_URL=sqlite:///rnp_local.db
        RNP_SECRET_KEY=change-me-in-production
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env from project root
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@dataclass
class RNPConfig:
    """Runtime configuration loaded from environment."""

    # --- LLM Provider Keys ---
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    xai_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    deepseek_api_key: Optional[str] = None

    # --- Evidence Search ---
    brave_search_api_key: Optional[str] = None
    serpapi_key: Optional[str] = None

    # --- Database ---
    database_url: str = "sqlite:///rnp_local.db"

    # --- Security ---
    secret_key: str = "change-me-in-production"
    rate_limit_per_minute: int = 100
    rate_limit_enterprise: int = 10000

    # --- Engine Defaults ---
    similarity_threshold: float = 0.60
    default_strategy: str = "majority_vote"
    max_agents_per_org: int = 50

    # --- Feature Flags ---
    enable_openai: bool = False
    enable_anthropic: bool = False
    enable_google: bool = False
    enable_xai: bool = False
    enable_groq: bool = False
    enable_deepseek: bool = False
    enable_evidence_search: bool = True

    # --- AWS Configuration ---
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_default_region: str = "us-east-1"

    @classmethod
    def from_env(cls) -> "RNPConfig":
        """Load configuration from environment variables."""
        openai_key = os.getenv("OPENAI_API_KEY")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        google_key = os.getenv("GOOGLE_API_KEY")
        xai_key = os.getenv("XAI_API_KEY")
        groq_key = os.getenv("GROQ_API_KEY")
        deepseek_key = os.getenv("DEEPSEEK_API_KEY")

        return cls(
            openai_api_key=openai_key,
            anthropic_api_key=anthropic_key,
            google_api_key=google_key,
            xai_api_key=xai_key,
            groq_api_key=groq_key,
            deepseek_api_key=deepseek_key,
            brave_search_api_key=os.getenv("BRAVE_SEARCH_API_KEY"),
            serpapi_key=os.getenv("SERPAPI_KEY"),
            database_url=os.getenv("DATABASE_URL", "sqlite:///rnp_local.db"),
            secret_key=os.getenv("RNP_SECRET_KEY", "change-me-in-production"),
            rate_limit_per_minute=int(os.getenv("RNP_RATE_LIMIT", "100")),
            similarity_threshold=float(os.getenv("RNP_SIMILARITY_THRESHOLD", "0.75")),
            default_strategy=os.getenv("RNP_DEFAULT_STRATEGY", "majority_vote"),
            max_agents_per_org=int(os.getenv("RNP_MAX_AGENTS_PER_ORG", "50")),
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            aws_default_region=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
            enable_openai=bool(openai_key),
            enable_anthropic=bool(anthropic_key),
            enable_google=bool(google_key),
            enable_xai=bool(xai_key),
            enable_groq=bool(groq_key),
            enable_deepseek=bool(deepseek_key),
            enable_evidence_search=True,  # Always on now with SerpAPI
        )


# Singleton instance
settings = RNPConfig.from_env()
