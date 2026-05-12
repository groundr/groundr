"""
RNP Human Summarizer — Translates arbitration results into human-friendly answers.

Uses a high-quality LLM to synthesize the consensus claim, disagreement data,
and evidence into a concise, natural-language response suitable for end users.
"""

from __future__ import annotations

import json
import logging
from typing import Optional

import httpx

from .config import settings

logger = logging.getLogger(__name__)


class HumanSummarizer:
    """Post-arbitration summarization layer.

    Takes the raw technical output from RNP arbitration and produces
    a "dictionary-style" human answer using an LLM synthesis prompt.
    """

    # Preferred provider order — use whichever key is available
    _PROVIDERS = [
        ("groq", "llama-3.3-70b-versatile"),
        ("gemini", "gemini-2.0-flash"),
        ("openai", "gpt-4o-mini"),
        ("anthropic", "claude-3-5-haiku-latest"),
    ]

    def __init__(self):
        self._provider = None
        self._api_key = None
        self._model = None
        self._select_provider()

    def _select_provider(self):
        """Pick the first available LLM provider."""
        key_map = {
            "groq": settings.groq_api_key,
            "gemini": settings.google_api_key,
            "openai": settings.openai_api_key,
            "anthropic": settings.anthropic_api_key,
        }
        for name, model in self._PROVIDERS:
            key = key_map.get(name)
            if key:
                self._provider = name
                self._api_key = key
                self._model = model
                logger.info(f"HumanSummarizer using: {name} ({model})")
                return
        logger.warning("HumanSummarizer: no API keys found, will use template fallback")

    async def summarize(
        self,
        query: str,
        consensus_claim: str,
        confidence: float,
        risk_level: str,
        models_queried: int,
        models_agreed: int,
        safe: bool,
        disagreements: Optional[list] = None,
    ) -> str:
        """Generate a human-friendly summary of the arbitration result.

        Returns a concise paragraph suitable for end-user display.
        Falls back to a template if no LLM is available.
        """
        if not self._provider:
            return self._template_fallback(
                query, consensus_claim, confidence, risk_level,
                models_queried, models_agreed, safe,
            )

        synthesis_prompt = self._build_prompt(
            query, consensus_claim, confidence, risk_level,
            models_queried, models_agreed, safe, disagreements or [],
        )

        try:
            return await self._call_llm(synthesis_prompt)
        except Exception as e:
            logger.error(f"HumanSummarizer LLM call failed: {e}")
            return self._template_fallback(
                query, consensus_claim, confidence, risk_level,
                models_queried, models_agreed, safe,
            )

    def _build_prompt(
        self,
        query: str,
        consensus_claim: str,
        confidence: float,
        risk_level: str,
        models_queried: int,
        models_agreed: int,
        safe: bool,
        disagreements: list,
    ) -> str:
        """Build the synthesis prompt for the LLM."""
        disagree_text = ""
        if disagreements:
            disagree_text = "\n".join(
                f"  - {d.get('model_a', '?')} vs {d.get('model_b', '?')}: "
                f"similarity {d.get('similarity', 0):.0%}"
                for d in disagreements[:3]
            )

        disagree_header = f"- Key disagreements:\n{disagree_text}" if disagree_text else "- No significant disagreements"
        return f"""You are Groundr's answer writer. Given the arbitration data below,
write a concise, definitive answer to the user's question. Write as if you are
a trusted encyclopedia — clear, factual, and helpful.

RULES:
- Lead with the direct answer to the question
- Mention the confidence level naturally (e.g., "with high confidence" or "evidence is mixed")
- If models disagreed, briefly note that without technical jargon
- Keep it under 100 words
- Do NOT mention "models", "AI", "arbitration", or "Groundr" — speak as if this is a direct factual answer
- Do NOT use markdown formatting

USER QUESTION: {query}

ARBITRATION DATA:
- Consensus claim: {consensus_claim}
- Confidence: {confidence:.0%}
- Risk level: {risk_level}
- Models queried: {models_queried}, agreed: {models_agreed}
- Safe to display: {safe}
{disagree_header}

Write the answer now:"""

    async def _call_llm(self, prompt: str) -> str:
        """Call the selected LLM provider."""
        if self._provider == "groq":
            return await self._call_groq(prompt)
        elif self._provider == "gemini":
            return await self._call_gemini(prompt)
        elif self._provider == "openai":
            return await self._call_openai(prompt)
        elif self._provider == "anthropic":
            return await self._call_anthropic(prompt)
        return self._template_fallback("", "", 0.0, "UNKNOWN", 0, 0, False)

    async def _call_groq(self, prompt: str) -> str:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self._model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.4,
                    "max_tokens": 256,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

    async def _call_gemini(self, prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:generateContent?key={self._api_key}"
        )
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.4, "maxOutputTokens": 256},
            })
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    async def _call_openai(self, prompt: str) -> str:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self._model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.4,
                    "max_tokens": 256,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

    async def _call_anthropic(self, prompt: str) -> str:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self._api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self._model,
                    "max_tokens": 256,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["content"][0]["text"].strip()

    @staticmethod
    def _template_fallback(
        query: str,
        consensus_claim: str,
        confidence: float,
        risk_level: str,
        models_queried: int,
        models_agreed: int,
        safe: bool,
    ) -> str:
        """Deterministic fallback when no LLM is available."""
        if safe and confidence >= 0.8:
            prefix = "Based on strong agreement across multiple sources"
        elif safe:
            prefix = "Based on moderate agreement across sources"
        elif confidence >= 0.4:
            prefix = "Note: sources showed mixed views on this topic"
        else:
            prefix = "Caution: there is significant uncertainty about this"

        return f"{prefix}: {consensus_claim}"


# Singleton instance
human_summarizer = HumanSummarizer()
