"""
RNP Query Classifier — Determines the type of query before processing.

Classifies queries into: FACTUAL, OPINION, FORECAST, PROCEDURAL.
Each type gets different verification treatment:
  - FACTUAL: strict grounding, SerpAPI required
  - OPINION: multi-perspective synthesis, no single truth
  - FORECAST: probabilistic framing, never "verified"
  - PROCEDURAL: step-by-step synthesis, lower grounding bar
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Optional

import httpx
from pydantic import BaseModel, Field

from .config import settings


class QueryType(str, Enum):
    FACTUAL = "factual"
    OPINION = "opinion"
    FORECAST = "forecast"
    PROCEDURAL = "procedural"
    EXISTENCE_CHECK = "existence_check"  # e.g., "is there a world record for..."


class QueryClassification(BaseModel):
    """Result of classifying a user query."""
    query_type: QueryType = Field(description="The type of query")
    confidence: float = Field(ge=0.0, le=1.0, description="Classifier confidence")
    reasoning: str = Field(description="Why this classification was chosen")
    requires_grounding: bool = Field(description="Whether SerpAPI grounding is required")
    is_time_sensitive: bool = Field(default=False, description="Whether the answer may change over time")


# Fast keyword-based pre-classifier (no API call needed)
_FORECAST_SIGNALS = [
    "will ", "predict", "forecast", "future", "next year", "by 20",
    "going to", "expected to", "likely to", "in the next",
]
_OPINION_SIGNALS = [
    "better", "worse", "should", "good or bad", "worth it",
    "best ", "worst ", "opinion", "think about", "pros and cons",
    "is it worth", "recommend",
]
_PROCEDURAL_SIGNALS = [
    "how to", "how do", "how can", "steps to", "guide to",
    "tutorial", "explain how", "way to ", "method for",
]
_EXISTENCE_SIGNALS = [
    "is there a", "does a", "are there", "exists", "record holder for",
    "official record", "who holds the", "has anyone",
]


def _fast_classify(query: str) -> Optional[QueryClassification]:
    """
    Fast keyword-based classification. Returns None if uncertain,
    allowing the LLM classifier to take over.
    """
    q = query.lower().strip()

    # Check forecast signals
    forecast_hits = sum(1 for s in _FORECAST_SIGNALS if s in q)
    if forecast_hits >= 2:
        return QueryClassification(
            query_type=QueryType.FORECAST,
            confidence=0.85,
            reasoning=f"Query contains {forecast_hits} forecast signals",
            requires_grounding=False,
            is_time_sensitive=True,
        )

    # Check opinion signals
    opinion_hits = sum(1 for s in _OPINION_SIGNALS if s in q)
    if opinion_hits >= 2:
        return QueryClassification(
            query_type=QueryType.OPINION,
            confidence=0.80,
            reasoning=f"Query contains {opinion_hits} opinion/comparison signals",
            requires_grounding=False,
        )

    # Check procedural signals
    procedural_hits = sum(1 for s in _PROCEDURAL_SIGNALS if s in q)
    if procedural_hits >= 1:
        return QueryClassification(
            query_type=QueryType.PROCEDURAL,
            confidence=0.85,
            reasoning="Query asks for steps or instructions",
            requires_grounding=False,
        )

    # Check existence signals
    existence_hits = sum(1 for s in _EXISTENCE_SIGNALS if s in q)
    if existence_hits >= 2:
        return QueryClassification(
            query_type=QueryType.EXISTENCE_CHECK,
            confidence=0.80,
            reasoning="Query asks about the existence of a record or fact",
            requires_grounding=True,
        )

    # If it starts with "what is", "who is", "where is", "when did" → likely factual
    factual_starters = [
        "what is", "who is", "where is", "when did", "when was",
        "how many", "how much", "how far", "how old", "how tall",
        "what are the", "what was the", "what were",
        "population of", "capital of", "president of",
    ]
    for starter in factual_starters:
        if q.startswith(starter) or starter in q:
            return QueryClassification(
                query_type=QueryType.FACTUAL,
                confidence=0.85,
                reasoning=f"Query matches factual pattern: '{starter}'",
                requires_grounding=True,
                is_time_sensitive="population" in q or "president" in q or "current" in q,
            )

    return None  # Uncertain — use LLM classifier


async def classify_query(query: str, domain: str = "general") -> QueryClassification:
    """
    Classify a query into FACTUAL / OPINION / FORECAST / PROCEDURAL.

    Uses a fast keyword check first. Falls back to Groq LLM if uncertain.
    """
    # Try fast classification first
    fast_result = _fast_classify(query)
    if fast_result and fast_result.confidence >= 0.8:
        return fast_result

    # LLM-based classification via Groq (fast model)
    classify_prompt = (
        "Classify this query into exactly ONE type. Respond with JSON:\n"
        '{"type": "factual|opinion|forecast|procedural|existence_check", '
        '"confidence": 0.0-1.0, '
        '"reasoning": "<brief reason>", '
        '"time_sensitive": true|false}\n\n'
        "Definitions:\n"
        "- factual: has a single verifiable answer (e.g., 'What is the speed of light?')\n"
        "- opinion: subjective or debated (e.g., 'Is coffee good for you?')\n"
        "- forecast: about the future (e.g., 'Will AI replace jobs?')\n"
        "- procedural: asks how to do something (e.g., 'How do I bake bread?')\n"
        "- existence_check: asks if a record or fact exists (e.g., 'is there a world record for...')\n\n"
        f"Domain: {domain}\n"
        f"Query: {query}"
    )

    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                json={
                    "model": "llama-3.1-8b-instant",
                    "messages": [{"role": "user", "content": classify_prompt}],
                    "temperature": 0.1,
                    "max_tokens": 150,
                    "response_format": {"type": "json_object"},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            raw = data["choices"][0]["message"]["content"].strip()
            parsed = json.loads(raw)

            qtype = parsed.get("type", "factual")
            return QueryClassification(
                query_type=QueryType(qtype),
                confidence=float(parsed.get("confidence", 0.7)),
                reasoning=parsed.get("reasoning", "LLM classification"),
                requires_grounding=qtype in ("factual", "existence_check"),
                is_time_sensitive=parsed.get("time_sensitive", False),
            )
    except Exception as e:
        print(f"Query classification failed: {e}")
        # Default to factual with grounding required (safest default)
        return QueryClassification(
            query_type=QueryType.FACTUAL,
            confidence=0.5,
            reasoning="Classification failed — defaulting to factual (safest)",
            requires_grounding=True,
        )
