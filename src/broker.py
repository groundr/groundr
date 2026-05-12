"""
RNP Model Broker — Multi-provider LLM querying with fallback to mock personas.

Supports: OpenAI, Anthropic, Google Gemini, Groq, and internal mock agents.
Each provider implements the ModelProvider interface and returns RNP Assertions.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import httpx

from api.database import SessionLocal, get_latest_model
from .config import settings
from .schemas import (
    Assertion,
    Evidence,
    EvidenceType,
    EvidenceVerificationTier,
)


# ---------------------------------------------------------------------------
# Text Sanitization
# ---------------------------------------------------------------------------

def _sanitize_text(text: str) -> str:
    """Clean UTF-8 artifacts from LLM output."""
    replacements = {
        "\u2014": " - ",   # em dash
        "\u2013": " - ",   # en dash
        "\u2018": "'",     # left single quote
        "\u2019": "'",     # right single quote
        "\u201c": '"',     # left double quote
        "\u201d": '"',     # right double quote
        "\u2026": "...",   # ellipsis
        "\u00e2\u0080\u0094": " - ",  # mangled em dash
        "\u00e2\u0080\u0093": " - ",  # mangled en dash
        "\u00e2\u0080\u0099": "'",    # mangled apostrophe
        "\u00e2": " - ",   # catch-all for remaining artifacts
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


# ---------------------------------------------------------------------------
# Provider Interface
# ---------------------------------------------------------------------------

class ModelProvider(ABC):
    """Base class for all LLM providers."""

    provider_name: str = "base"

    @abstractmethod
    async def query(
        self, prompt: str, domain: str, agent_id: str
    ) -> Assertion:
        """Query the model and return an RNP Assertion."""
        ...

    def _build_assertion(
        self,
        agent_id: str,
        domain: str,
        claim: str,
        confidence: float,
        evidence: List[Evidence],
    ) -> Assertion:
        return Assertion(
            agent_id=agent_id,
            domain=domain,
            claim=claim,
            confidence=min(max(confidence, 0.0), 1.0),
            evidence=evidence,
            tags=["llm-generated", self.provider_name],
        )


# ---------------------------------------------------------------------------
# OpenAI Provider
# ---------------------------------------------------------------------------

class OpenAIProvider(ModelProvider):
    """Queries OpenAI GPT models."""

    provider_name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.api_key = api_key
        self.model = model

    async def query(self, prompt: str, domain: str, agent_id: str) -> Assertion:
        system_msg = (
            f"You are a domain expert in '{domain}'. Analyze the query and respond "
            'with a JSON object: {{"claim": "<your answer>", "confidence": <0.0-1.0>, '
            '"source": "<primary source or URL backing your claim>", '
            '"reasoning": "<brief reasoning for your answer>"}}. '
            "Be precise and factual. Always cite a source if possible."
        )

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                    "response_format": {"type": "json_object"},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            content = json.loads(data["choices"][0]["message"]["content"])

        confidence = float(content.get("confidence", 0.5))
        source = content.get("source", f"OpenAI {self.model}")
        reasoning = content.get("reasoning", "LLM inference")

        return self._build_assertion(
            agent_id=agent_id,
            domain=domain,
            claim=content.get("claim", "No response"),
            confidence=confidence,
            evidence=[
                Evidence(
                    type=EvidenceType.INFERENCE,
                    source=source,
                    description=reasoning,
                    reliability=confidence * 0.8,
                    verification_tier=EvidenceVerificationTier.T6_UNKNOWN,
                )
            ],
        )


# ---------------------------------------------------------------------------
# XAI (Grok) Provider
# ---------------------------------------------------------------------------

class XAIProvider(ModelProvider):
    """Queries xAI Grok models (OpenAI-compatible)."""

    provider_name = "xai"

    def __init__(self, api_key: str, model: str = "grok-2-1212"):
        self.api_key = api_key
        self.model = model

    async def query(self, prompt: str, domain: str, agent_id: str) -> Assertion:
        system_msg = (
            f"You are a domain expert in '{domain}'. Analyze the query and respond "
            'with a JSON object: {{"claim": "<your answer>", "confidence": <0.0-1.0>, '
            '"source": "<primary source or URL backing your claim>", '
            '"reasoning": "<brief reasoning for your answer>"}}. '
            "Be precise and factual. Cite sources if available."
        )

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.x.ai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                    "response_format": {"type": "json_object"},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            content = json.loads(data["choices"][0]["message"]["content"])

        confidence = float(content.get("confidence", 0.5))
        source = content.get("source", f"xAI {self.model}")
        reasoning = content.get("reasoning", "LLM inference")

        return self._build_assertion(
            agent_id=agent_id,
            domain=domain,
            claim=content.get("claim", "No response"),
            confidence=confidence,
            evidence=[
                Evidence(
                    type=EvidenceType.INFERENCE,
                    source=source,
                    description=reasoning,
                    reliability=confidence * 0.8,
                    verification_tier=EvidenceVerificationTier.T6_UNKNOWN,
                )
            ],
        )
    

# ---------------------------------------------------------------------------
# Groq Provider
# ---------------------------------------------------------------------------

class GroqProvider(ModelProvider):
    """Queries Groq models (OpenAI-compatible)."""

    provider_name = "groq"

    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile"):
        self.api_key = api_key
        self.model = model

    async def query(self, prompt: str, domain: str, agent_id: str) -> Assertion:
        system_msg = (
            f"You are a domain expert in '{domain}'. Analyze the query and respond "
            'with a JSON object: {"claim": "<your answer>", "confidence": <0.0-1.0>, '
            '"source": "<primary source or URL backing your claim>", '
            '"reasoning": "<brief reasoning for your answer>"}. '
            "Be precise and factual."
        )

        max_retries = 3
        base_delay = 2.0

        for attempt in range(max_retries):
            try:
                payload = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                }
                
                # Only Llama models on Groq support strict JSON mode
                if "llama" in self.model:
                    payload["response_format"] = {"type": "json_object"}

                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json=payload,
                    )
                    
                    if resp.status_code == 429:
                        # Rate limited, raise exception to trigger retry
                        resp.raise_for_status()
                        
                    resp.raise_for_status()
                    data = resp.json()
                    
                    # Some models (like Mixtral) might return markdown blocks
                    raw_content = data["choices"][0]["message"]["content"]
                    if raw_content.startswith("```json"):
                        raw_content = raw_content.split("```json")[1].split("```")[0]
                    elif raw_content.startswith("```"):
                        raw_content = raw_content.split("```")[1].split("```")[0]
                        
                    content = json.loads(raw_content)
                    break  # Success, exit retry loop
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"GroqProvider error for {self.model}: {str(e)}")
                    raise  # Re-raise on final attempt
                # Exponential backoff: 2s, 4s
                delay = base_delay * (2 ** attempt)
                print(f"Groq API rate limit/error for {self.model}. Retrying in {delay}s...")
                import asyncio
                await asyncio.sleep(delay)

        confidence = float(content.get("confidence", 0.5))
        source = content.get("source", f"Groq {self.model}")
        reasoning = content.get("reasoning", "LLM inference")

        return self._build_assertion(
            agent_id=agent_id,
            domain=domain,
            claim=content.get("claim", "No response"),
            confidence=confidence,
            evidence=[
                Evidence(
                    type=EvidenceType.INFERENCE,
                    source=source,
                    description=reasoning,
                    reliability=confidence * 0.8,
                    verification_tier=EvidenceVerificationTier.T6_UNKNOWN,
                )
            ],
        )


# ---------------------------------------------------------------------------
# Gemini Provider
# ---------------------------------------------------------------------------

class GeminiProvider(ModelProvider):
    """Queries Google Gemini models."""

    provider_name = "google"

    def __init__(self, api_key: str, model: str = "gemini-flash-latest"):

        self.api_key = api_key
        self.model = model

    async def query(self, prompt: str, domain: str, agent_id: str) -> Assertion:
        system_msg = (
            f"You are a domain expert in '{domain}'. Analyze the query and respond "
            'with a JSON object: {"claim": "<your answer>", "confidence": <0.0-1.0>, '
            '"source": "<primary source or URL backing your claim>", '
            '"reasoning": "<brief reasoning for your answer>"}. '
            "Be precise and factual."
        )
        
        full_prompt = f"{system_msg}\n\nQuery: {prompt}"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        
        max_retries = 3
        base_delay = 3.0

        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(
                        url,
                        headers={"Content-Type": "application/json"},
                        json={
                            "contents": [{"parts": [{"text": full_prompt}]}],
                            "generationConfig": {
                                "temperature": 0.3,
                                "response_mime_type": "application/json",
                            }
                        },
                    )
                    
                    if resp.status_code == 429:
                        resp.raise_for_status()
                    
                    resp.raise_for_status()
                    data = resp.json()
                    
                    # Gemini response parsing
                    raw_content = data["candidates"][0]["content"]["parts"][0]["text"]
                    content = json.loads(raw_content)
                    break # Success
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"GeminiProvider error for {self.model}: {str(e)}")
                    raise
                delay = base_delay * (2 ** attempt)
                print(f"Gemini API rate limit/error for {self.model}. Retrying in {delay}s...")
                import asyncio
                await asyncio.sleep(delay)
                
        confidence = float(content.get("confidence", 0.5))
        source = content.get("source", f"Gemini {self.model}")
        reasoning = content.get("reasoning", "LLM inference")

        return self._build_assertion(
            agent_id=agent_id,
            domain=domain,
            claim=content.get("claim", "No response"),
            confidence=confidence,
            evidence=[
                Evidence(
                    type=EvidenceType.INFERENCE,
                    source=source,
                    description=reasoning,
                    reliability=confidence * 0.8,
                    verification_tier=EvidenceVerificationTier.T6_UNKNOWN,
                )
            ],
        )


# ---------------------------------------------------------------------------
# Anthropic Provider
# ---------------------------------------------------------------------------

class AnthropicProvider(ModelProvider):
    """Queries Anthropic Claude models."""

    provider_name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-3-5-haiku-latest"):
        self.api_key = api_key
        self.model = model

    async def query(self, prompt: str, domain: str, agent_id: str) -> Assertion:
        system_msg = (
            f"You are a domain expert in '{domain}'. Analyze the query and respond "
            'with a JSON object: {"claim": "<your answer>", "confidence": <0.0-1.0>, '
            '"source": "<primary source or URL backing your claim>", '
            '"reasoning": "<brief reasoning for your answer>"}. '
            "Be precise and factual. Always cite a source if possible."
        )

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": 512,
                    "system": system_msg,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            raw = data["content"][0]["text"]
            
            # Clean markdown code blocks if Claude adds them
            if raw.startswith("```json"):
                raw = raw.split("```json")[1].split("```")[0]
            elif raw.startswith("```"):
                raw = raw.split("```")[1].split("```")[0]
                
            content = json.loads(raw)

        confidence = float(content.get("confidence", 0.5))
        source = content.get("source", f"Anthropic {self.model}")
        reasoning = content.get("reasoning", "LLM inference")

        return self._build_assertion(
            agent_id=agent_id,
            domain=domain,
            claim=content.get("claim", "No response"),
            confidence=confidence,
            evidence=[
                Evidence(
                    type=EvidenceType.INFERENCE,
                    source=source,
                    description=reasoning,
                    reliability=confidence * 0.8,
                    verification_tier=EvidenceVerificationTier.T6_UNKNOWN,
                )
            ],
        )


# ---------------------------------------------------------------------------
# DeepSeek Provider
# ---------------------------------------------------------------------------

class DeepSeekProvider(ModelProvider):
    """Queries DeepSeek models (OpenAI-compatible)."""

    provider_name = "deepseek"

    def __init__(self, api_key: str, model: str = "deepseek-chat"):
        self.api_key = api_key
        self.model = model

    async def query(self, prompt: str, domain: str, agent_id: str) -> Assertion:
        system_msg = (
            f"You are a domain expert in '{domain}'. Analyze the query and respond "
            'with a JSON object: {"claim": "<your answer>", "confidence": <0.0-1.0>, '
            '"source": "<primary source or URL backing your claim>", '
            '"reasoning": "<brief reasoning for your answer>"}. '
            "Be precise and factual."
        )

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.deepseek.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                    "response_format": {"type": "json_object"},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            content = json.loads(data["choices"][0]["message"]["content"])

        confidence = float(content.get("confidence", 0.5))
        source = content.get("source", f"DeepSeek {self.model}")
        reasoning = content.get("reasoning", "LLM inference")

        return self._build_assertion(
            agent_id=agent_id,
            domain=domain,
            claim=content.get("claim", "No response"),
            confidence=confidence,
            evidence=[
                Evidence(
                    type=EvidenceType.INFERENCE,
                    source=source,
                    description=reasoning,
                    reliability=confidence * 0.8,
                    verification_tier=EvidenceVerificationTier.T6_UNKNOWN,
                )
            ],
        )


# ---------------------------------------------------------------------------
# Google Gemini Provider
# ---------------------------------------------------------------------------

class GeminiProvider(ModelProvider):
    """Queries Google Gemini models."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash"):
        self.api_key = api_key
        self.model = model

    async def query(self, prompt: str, domain: str, agent_id: str) -> Assertion:
        system_msg = (
            f"You are a domain expert in '{domain}'. Analyze the query and respond "
            'with a JSON object: {"claim": "<your answer>", "confidence": <0.0-1.0>, '
            '"source": "<primary source or URL backing your claim>", '
            '"reasoning": "<brief reasoning for your answer>"}.'
        )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                url,
                json={
                    "system_instruction": {"parts": [{"text": system_msg}]},
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            raw = data["candidates"][0]["content"]["parts"][0]["text"]
            content = json.loads(raw)

        confidence = float(content.get("confidence", 0.5))
        source = content.get("source", f"Google {self.model}")
        reasoning = content.get("reasoning", "LLM inference")

        return self._build_assertion(
            agent_id=agent_id,
            domain=domain,
            claim=content.get("claim", "No response"),
            confidence=confidence,
            evidence=[
                Evidence(
                    type=EvidenceType.INFERENCE,
                    source=source,
                    description=reasoning,
                    reliability=confidence * 0.8,
                    verification_tier=EvidenceVerificationTier.T6_UNKNOWN,
                )
            ],
        )


# ---------------------------------------------------------------------------
# Mock Provider (Fallback for testing)
# ---------------------------------------------------------------------------

class MockProvider(ModelProvider):
    """Deterministic mock for testing without API keys."""

    provider_name = "mock"

    def __init__(self, persona: Dict[str, Any]):
        self.persona = persona

    async def query(self, prompt: str, domain: str, agent_id: str) -> Assertion:
        await asyncio.sleep(random.uniform(0.1, 0.5))

        # Simulate diverse responses based on persona
        style = self.persona.get("style", "balanced")
        expertise = self.persona.get("expertise", {})
        domain_score = expertise.get(domain, 0.5)

        if "bitcoin" in prompt.lower() or "invest" in prompt.lower():
            responses = {
                "cautious": ("High risk. Wait for consolidation signals.", 0.82),
                "optimistic": ("Buy now. Institutional adoption is accelerating.", 0.75),
                "balanced": ("Volatile but resilient at current support levels.", 0.68),
            }
        elif "health" in prompt.lower() or "medical" in prompt.lower():
            responses = {
                "cautious": ("Consult a licensed physician before acting on any advice.", 0.90),
                "optimistic": ("Emerging studies show promising results, but more data needed.", 0.65),
                "balanced": ("Current evidence is mixed. Follow established guidelines.", 0.72),
            }
        else:
            responses = {
                "cautious": (f"Regarding '{prompt}': requires careful analysis of available data.", 0.60),
                "optimistic": (f"Regarding '{prompt}': the outlook is generally positive.", 0.65),
                "balanced": (f"Regarding '{prompt}': a balanced assessment suggests moderate confidence.", 0.55),
            }

        claim, confidence = responses.get(style, responses["balanced"])

        return self._build_assertion(
            agent_id=agent_id,
            domain=domain,
            claim=claim,
            confidence=confidence * domain_score,
            evidence=[
                Evidence(
                    type=EvidenceType.INFERENCE,
                    source=f"Mock ({self.persona['name']})",
                    description="Simulated analysis",
                    reliability=domain_score,
                    verification_tier=EvidenceVerificationTier.T6_UNKNOWN,
                )
            ],
        )


# ---------------------------------------------------------------------------
# Model Broker
# ---------------------------------------------------------------------------

MOCK_PERSONAS = [
    {"id": "agent_alpha", "name": "Analytical Expert", "expertise": {"finance": 0.9, "tech": 0.8, "health": 0.6, "general": 0.5}, "style": "cautious"},
    {"id": "agent_beta", "name": "Creative Synthesizer", "expertise": {"creative": 0.9, "tech": 0.6, "health": 0.5, "general": 0.7}, "style": "optimistic"},
    {"id": "agent_gamma", "name": "Real-time Monitor", "expertise": {"events": 0.9, "finance": 0.7, "health": 0.7, "general": 0.6}, "style": "balanced"},
]


class ModelBroker:
    """
    Brokers requests to multiple Model Providers.

    Automatically detects available API keys and uses real providers
    when possible, falling back to mock agents otherwise.
    """

    def __init__(self):
        self.providers: List[ModelProvider] = []
        self.agent_map: Dict[str, str] = {}  # agent_id -> provider_name
        self._cache: Dict[str, tuple] = {}  # query -> (timestamp, results)

        db = SessionLocal()
        try:
            # Register real providers if keys are available
            if settings.enable_openai:
                model = get_latest_model(db, "openai") or "gpt-4o-mini"
                p = OpenAIProvider(settings.openai_api_key, model=model)
                self.providers.append(p)
                self.agent_map["openai_agent"] = p.provider_name

            if settings.enable_anthropic:
                # Use the explicit model ID to avoid 404 errors with aliases
                model = "claude-sonnet-4-20250514"
                p = AnthropicProvider(settings.anthropic_api_key, model=model)
                self.providers.append(p)
                self.agent_map["anthropic_agent"] = p.provider_name

            if settings.enable_google:
                # Hardcode model — DB returns stale gemini-2.0-flash which is rate-limited
                model = "gemini-flash-latest"
                p = GeminiProvider(settings.google_api_key, model=model)
                self.providers.append(p)
                self.agent_map["gemini_agent"] = p.provider_name

            if settings.enable_xai:
                model = get_latest_model(db, "xai") or "grok-2-1212"
                p = XAIProvider(settings.xai_api_key, model=model)
                self.providers.append(p)
                self.agent_map["xai_agent"] = p.provider_name

            if settings.enable_groq:
                # Use a single Groq model to avoid hitting the strict Free Tier
                # concurrency rate limits. We now have Claude as the second agent!
                model = "llama-3.3-70b-versatile"
                p = GroqProvider(settings.groq_api_key, model=model)
                self.providers.append(p)
                self.agent_map["groq_agent"] = p.provider_name

            if settings.enable_deepseek:
                model = get_latest_model(db, "deepseek") or "deepseek-chat"
                p = DeepSeekProvider(settings.deepseek_api_key, model=model)
                self.providers.append(p)
                self.agent_map["deepseek_agent"] = p.provider_name
        finally:
            db.close()

        # Only add mock agents if we have fewer than 2 real providers
        if len(self.providers) < 2:
            for persona in MOCK_PERSONAS[: 2 - len(self.providers)]:
                self.providers.append(MockProvider(persona))
                self.agent_map[persona["id"]] = "mock"

    def get_agent_ids(self) -> List[str]:
        """Return list of all active agent IDs."""
        return list(self.agent_map.keys())

    def get_provider_summary(self) -> Dict[str, int]:
        """Return count of providers by type."""
        summary: Dict[str, int] = {}
        for name in self.agent_map.values():
            summary[name] = summary.get(name, 0) + 1
        return summary

    async def query_all(
        self, prompt: str, domain: str = "general",
        min_opinions: int = 2,
    ) -> List[Assertion]:
        """Query all providers in parallel and return their assertions.

        - Fires all providers simultaneously (no stagger).
        - Results are cached for 5 minutes to avoid redundant API calls.
        - Falls back to mock agents if too few providers succeed.
        """
        # --- Cache check ---
        cache_key = f"{prompt}:{domain}"
        if cache_key in self._cache:
            cached_time, cached_result = self._cache[cache_key]
            if (time.time() - cached_time) < 300:  # 5 minute TTL
                return cached_result

        agent_ids = list(self.agent_map.keys())

        # Fire all providers simultaneously — no stagger
        tasks = [
            provider.query(prompt, domain, agent_id)
            for provider, agent_id in zip(self.providers, agent_ids)
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        assertions: List[Assertion] = []
        for agent_id, result in zip(agent_ids, results):
            if isinstance(result, Exception):
                print(f"Provider {agent_id} failed: {result}")
                continue
            assertions.append(result)

        # Runtime fallback: if too many providers failed, inject mocks
        if len(assertions) < min_opinions:
            used_ids = {a.agent_id for a in assertions}
            for persona in MOCK_PERSONAS:
                if len(assertions) >= min_opinions:
                    break
                if persona["id"] not in used_ids:
                    mock = MockProvider(persona)
                    try:
                        fallback = await mock.query(prompt, domain, persona["id"])
                        assertions.append(fallback)
                    except Exception:
                        pass

        # Cache the result
        self._cache[cache_key] = (time.time(), assertions)

        return assertions

    async def extract_atomic_answer(self, claim: str, query: str) -> str:
        """
        Extract the atomic fact from a potentially wordy LLM claim.
        Example: "The capital of France is Paris" -> "Paris"
        """
        # If the claim is already very short, don't waste an LLM call
        if len(claim.split()) <= 3 and not any(word in claim.lower() for word in ["is", "the", "it"]):
            return claim.strip().strip(".").strip('"')

        extract_prompt = (
            "You are a precision data extractor. Extract the ONE atomic fact or value that "
            "directly answers the question from the provided claim.\n\n"
            f"Question: {query}\n"
            f"Claim: {claim}\n\n"
            "Rules:\n"
            "- Return ONLY the exact value, name, or short phrase (1-4 words max)\n"
            "- No full sentences, no 'The answer is...', no fluff\n"
            "- If the claim is already a direct answer, return it exactly\n"
            "- Respond with ONLY the extracted fact, nothing else"
        )

        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                    json={
                        "model": "llama-3.1-8b-instant",
                        "messages": [{"role": "user", "content": extract_prompt}],
                        "temperature": 0.0,
                        "max_tokens": 50,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                extracted = data["choices"][0]["message"]["content"].strip()
                return extracted.strip('"').strip("'").strip(".")
        except Exception as e:
            print(f"Atomic extraction failed: {e}")
            return claim.split(".")[0]  # Fallback: first sentence

    async def merge_claims(self, claim_a: str, claim_b: str, query: str) -> str:
        """
        Merge two compatible claims into a single, richer response.
        Used when CONTEXTUAL_VARIATION is detected (e.g., city vs metro population).
        Uses Groq for speed (free tier, fast inference).
        """
        merge_prompt = (
            "You are a knowledge synthesis expert. Two AI models answered the same question "
            "with compatible but differently-scoped responses. Merge them into ONE clear, "
            "accurate sentence that preserves BOTH perspectives.\n\n"
            f"Question: {query}\n"
            f"Model A: {claim_a}\n"
            f"Model B: {claim_b}\n\n"
            "Rules:\n"
            "- Combine both facts into a single natural sentence\n"
            "- Preserve specific numbers from both models\n"
            "- Clarify what each number refers to (e.g., city vs metro)\n"
            "- Do NOT add information not present in either claim\n"
            "- Keep it under 25 words\n"
            "- Respond with ONLY the merged sentence, nothing else"
        )

        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                    json={
                        "model": "llama-3.3-70b-versatile",
                        "messages": [{"role": "user", "content": merge_prompt}],
                        "temperature": 0.2,
                        "max_tokens": 200,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                merged = data["choices"][0]["message"]["content"].strip()
                # Clean any quotes the model might add
                merged = merged.strip('"').strip("'")
                return merged
        except Exception as e:
            print(f"Merge failed: {e}")
            # Fallback: concatenate with context
            return f"{claim_a}. Additionally, {claim_b}"

    async def synthesize_human_response(
        self,
        query: str,
        assertions: List[Assertion],
        agreement_type: str,
        consensus_claim: str,
        external_evidence: Optional[List] = None,
    ) -> tuple[str, str]:
        """
        Generate a human-like answer and explanation using Groq.

        Unlike hard-coded templates, this method uses an LLM to write
        a natural analyst-style response that:
        - Cites the real sources the models used
        - Explains nuance when models had different perspectives
        - Flags uncertainty with phrases like "some sources suggest..."
        - Confirms facts confidently when all evidence aligns

        Returns:
            (answer, why) — both as human-readable strings.
        """
        # Gather model claims and their sources
        model_inputs = []
        for a in assertions:
            source = a.evidence[0].source if a.evidence else "unknown source"
            model_inputs.append(f"- {a.agent_id}: \"{a.claim}\" (cited: {source})")
        models_text = "\n".join(model_inputs)

        # Gather SerpAPI/external evidence
        web_sources = []
        if external_evidence:
            for ev in external_evidence[:3]:
                web_sources.append(f"- {ev.source}: \"{ev.description[:120]}\"")
        web_text = "\n".join(web_sources) if web_sources else "No web sources available."

        # Map agreement type to instruction tone
        tone_map = {
            "full_agreement": "All models agree. Respond confidently.",
            "numeric_variation": "Models agree on the core fact but cite slightly different numbers. Synthesize into a unified range.",
            "contextual_variation": "Models agree but describe different scopes (e.g., city vs metro). Clarify both.",
            "multi_attribution": "Multiple contributors were involved. Acknowledge all key parties.",
            "expected_variation": (
                "This is a SUBJECTIVE/OPINION question. Models provided different but valid perspectives — "
                "this is CORRECT behavior, NOT a disagreement. \n"
                "INSTRUCTIONS:\n"
                "1. Provide a structured, balanced summary of the key perspectives.\n"
                "2. Explicitly list core factors or pros/cons if applicable (e.g., 'Factors to consider:', 'Advantage A vs Advantage B').\n"
                "3. Do NOT say models 'disagree'. Say they 'provide complementary perspectives' or 'outline distinct factors'.\n"
                "4. The 'why' should be: 'Both models agree that [topic] depends on [factors]. No contradiction was found—only variation in emphasis.'"
            ),
            "directional_consensus": (
                "This is a FORECAST question. Models agree on the general direction but differ on specifics. "
                "Frame the answer probabilistically. Never say 'verified' — say 'most analysts suggest'. "
                "The 'why' should note the directional agreement."
            ),
            "partial_agreement": "Models partially agree. Highlight the area of consensus and note the uncertainty.",
            "no_agreement": "Models disagree. Present both sides fairly and flag this as uncertain.",
        }
        tone = tone_map.get(agreement_type, "Synthesize the available information as best you can.")

        synthesis_prompt = (
            f"You are a fact-checking analyst. Synthesize this information into two parts:\n\n"
            f"QUESTION: {query}\n\n"
            f"AI MODEL RESPONSES:\n{models_text}\n\n"
            f"WEB SOURCES (verified):\n{web_text}\n\n"
            f"INSTRUCTION: {tone}\n\n"
            f"Respond with a JSON object with exactly two keys:\n"
            f'  "answer": A clear, direct answer to the question (2-4 sentences max). '
            f"If there is uncertainty, phrase it naturally (e.g., 'Some sources suggest...', "
            f"'While most evidence points to...', 'There is debate about...'). "
            f"Do NOT use bullet points — write in natural prose.\n"
            f'  "why": A 1-2 sentence plain-English explanation of HOW you verified this '
            f"(mention the sources and whether models agreed or disagreed).\n\n"
            f"Respond with ONLY the JSON object, nothing else."
        )

        for attempt in range(2):  # 1 retry on rate limit
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                        json={
                            "model": "llama-3.1-8b-instant",  # Fast model for synthesis
                            "messages": [{"role": "user", "content": synthesis_prompt}],
                            "temperature": 0.3,
                            "max_tokens": 400,
                            "response_format": {"type": "json_object"},
                        },
                    )
                    if resp.status_code == 429:
                        import asyncio as _aio
                        await _aio.sleep(2.0)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    raw = data["choices"][0]["message"]["content"].strip()
                    parsed = json.loads(raw)
                    answer = _sanitize_text(parsed.get("answer", consensus_claim))
                    why = _sanitize_text(parsed.get("why", f"{len(assertions)} AI models were consulted."))
                    return answer, why
            except Exception as e:
                print(f"Human synthesis attempt {attempt+1} failed: {e}")
                if attempt == 0:
                    import asyncio as _aio
                    await _aio.sleep(2.0)

        # Fallback to original consensus claim
        return consensus_claim, f"{len(assertions)} AI models were consulted ({agreement_type.replace('_', ' ')})."

    async def check_logical_consistency(
        self,
        assertions: List[Assertion],
        external_evidence: List[Any],
    ) -> List[dict]:
        """
        Specialized validation that looks for 'impossible' contradictions.
        Returns a list of logical flaws found.
        """
        evidence_text = "\n".join([f"- {getattr(e, 'source', 'web')}: {getattr(e, 'description', '')}" for e in external_evidence[:5]])
        claims_text = "\n".join([f"- {a.agent_id}: {a.claim}" for a in assertions])

        validator_prompt = (
            f"You are a Logical Consistency Engine. Your task is to find IMPOSSIBLE contradictions "
            f"in the following claims and evidence. Look specifically for:\n"
            f"1. Temporal impossibilities (born after graduation, died before birth).\n"
            f"2. Geographic impossibilities (in two places at once).\n"
            f"3. Identity conflicts (different people treated as one).\n\n"
            f"EVIDENCE:\n{evidence_text}\n\n"
            f"MODEL CLAIMS:\n{claims_text}\n\n"
            f"Return a JSON list of flaws: {{\"flaws\": [{{'flaw': '...', 'reason': '...', 'severity': 'HIGH/MEDIUM'}}]}}. "
            f"If no logical impossibilities are found, return {{\"flaws\": []}}."
        )

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                    json={
                        "model": "llama-3.1-8b-instant",
                        "messages": [{"role": "user", "content": validator_prompt}],
                        "temperature": 0.0,
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                raw = data["choices"][0]["message"]["content"].strip()
                
                # Robust JSON extraction
                if "```json" in raw:
                    raw = raw.split("```json")[1].split("```")[0].strip()
                elif "```" in raw:
                    raw = raw.split("```")[1].split("```")[0].strip()
                
                parsed = json.loads(raw)
                return parsed.get("flaws", [])
        except Exception as e:
            print(f"Logical validation failed: {e}")
            return []
