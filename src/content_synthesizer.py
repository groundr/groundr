"""
RNP Content Synthesizer — Truth-Augmented Content Generation Engine.

Takes verified facts from the arbitration pipeline and synthesizes
polished, human-ready content in the requested format (essay, summary,
bullet points, report, or direct answer).

Key guarantee: The LLM is constrained to use ONLY verified ground-truth
facts. Any hallucinations detected by the arbitration pipeline are
corrected before synthesis.

ANTI-FABRICATION RULE: When evidence is insufficient, the synthesizer
MUST say "I don't have enough verified information" rather than
stitching together tangentially related facts into a false narrative.
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional

import httpx

from .config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Format Templates
# ---------------------------------------------------------------------------

FORMAT_INSTRUCTIONS = {
    "essay": (
        "Write a well-structured essay with an introduction, body paragraphs, and conclusion. "
        "Use natural prose with smooth transitions between ideas. "
        "Do NOT use bullet points or numbered lists."
    ),
    "summary": (
        "Write a concise 3-5 sentence summary that captures the key facts. "
        "Be direct and informative. No fluff."
    ),
    "bullet_points": (
        "Present the information as a structured list of bullet points. "
        "Group related points under clear subheadings if needed. "
        "Each bullet should be a complete, informative statement."
    ),
    "report": (
        "Write a formal report with clearly labeled sections: "
        "Overview, Key Findings, Analysis, and Conclusion. "
        "Reference the sources naturally (e.g., 'According to [source]...'). "
        "Use a professional, authoritative tone."
    ),
    "answer": (
        "Give a direct, concise answer to the question. "
        "Lead with the core fact, then add 1-2 sentences of supporting context. "
        "Keep it under 100 words. "
        "If the core finding is that something DOES NOT EXIST (a paper, person, study, etc.), "
        "state that clearly and STOP. Do NOT pad the response with loosely related information "
        "from adjacent topics. Do NOT list other real papers, people, or studies that are merely "
        "in the same field. A short, honest answer is always better than a long, padded one."
    ),
}

TONE_INSTRUCTIONS = {
    "professional": "Use a professional, authoritative tone suitable for business communication.",
    "casual": "Use a friendly, conversational tone that is easy to understand.",
    "academic": "Use an academic tone with precise language and formal structure.",
}


class ContentSynthesizer:
    """
    Generates polished, truth-grounded content using LLM synthesis.

    Uses the same provider waterfall as HumanSummarizer:
    Groq → Gemini → OpenAI → Anthropic
    """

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
                logger.info(f"ContentSynthesizer using: {name} ({model})")
                return
        logger.warning("ContentSynthesizer: no API keys found")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def extract_factual_queries(self, prompt: str) -> List[str]:
        """
        Extract the core factual question(s) from a user's content prompt.

        E.g., "Write a 500-word essay about the current US President"
              → ["Who is the current President of the United States?"]
        """
        extraction_prompt = (
            "You are a fact-extraction engine. Given the user's content request below, "
            "extract the core factual questions that need to be verified before writing.\n\n"
            "RULES:\n"
            "- Extract 1-3 specific, searchable questions\n"
            "- Each question should be a standalone factual query\n"
            "- If the prompt is purely creative/opinion, return an empty list\n"
            "- Return ONLY a JSON array of strings, nothing else\n\n"
            f'USER PROMPT: "{prompt}"\n\n'
            "JSON array of factual questions:"
        )

        try:
            raw = await self._call_llm(extraction_prompt, max_tokens=256, temperature=0.1)
            # Parse JSON array
            if "```" in raw:
                raw = raw.split("```")[1].split("```")[0].strip()
                if raw.startswith("json"):
                    raw = raw[4:].strip()
            queries = json.loads(raw)
            if isinstance(queries, list):
                return [q for q in queries if isinstance(q, str) and q.strip()]
        except Exception as e:
            logger.error(f"Factual query extraction failed: {e}")

        # Fallback: use the prompt itself as the query
        return [prompt]

    async def check_evidence_relevance(
        self,
        original_query: str,
        facts: List[dict],
    ) -> List[dict]:
        """
        LLM-based relevance filter: checks whether each 'verified fact'
        actually answers the user's question, or is merely tangentially
        related.

        Returns only the facts that DIRECTLY address the query.
        """
        if not facts:
            return []

        facts_block = "\n".join(
            f"  [{i}] \"{f['fact'][:200]}\" (from: {f.get('source', 'unknown')})"
            for i, f in enumerate(facts)
        )

        relevance_prompt = (
            "You are a strict relevance filter. Given a USER QUERY and a list of FACTS, "
            "return ONLY the indices of facts that DIRECTLY and SPECIFICALLY answer the query.\n\n"
            "RULES:\n"
            "- A fact is RELEVANT only if it contains information that directly answers the query.\n"
            "- A fact is IRRELEVANT if it is merely about the same general topic area "
            "but does not answer the specific question.\n"
            "- A fact about a different paper, different person, or different topic is IRRELEVANT "
            "even if it uses similar keywords.\n"
            "- Be STRICT. When in doubt, exclude the fact.\n\n"
            f'USER QUERY: "{original_query}"\n\n'
            f"FACTS:\n{facts_block}\n\n"
            "Return a JSON array of integer indices of RELEVANT facts only. "
            "If NONE are relevant, return an empty array [].\n"
            "JSON array:"
        )

        try:
            raw = await self._call_llm(relevance_prompt, max_tokens=128, temperature=0.0)
            if "```" in raw:
                raw = raw.split("```")[1].split("```")[0].strip()
                if raw.startswith("json"):
                    raw = raw[4:].strip()
            indices = json.loads(raw)
            if isinstance(indices, list):
                return [facts[i] for i in indices if isinstance(i, int) and 0 <= i < len(facts)]
        except Exception as e:
            logger.error(f"Relevance filtering failed: {e}")

        # If relevance check fails, return all facts (fail-open)
        return facts

    async def check_entity_alignment(
        self,
        original_query: str,
        facts: List[dict],
        citations: List[dict],
    ) -> dict:
        """
        Entity Verification Layer: checks whether the SPECIFIC entities
        referenced in the user's query (paper titles, author names, years,
        institutions) actually match what the evidence says.

        Detects the dangerous case where:
        - The general CONCEPT is correct (e.g., "neural collapse" is real)
        - But the specific ENTITY is wrong (wrong paper title, wrong author, wrong year)

        Returns:
            {
                "aligned": True/False,
                "entities_queried": [...],   # what the user asked about
                "entities_found": [...],     # what the evidence actually says
                "mismatches": [...]          # specific misalignments
            }
        """
        if not facts:
            return {"aligned": True, "entities_queried": [], "entities_found": [], "mismatches": []}

        facts_block = "\n".join(
            f"  - \"{f['fact'][:250]}\"" for f in facts[:8]
        )
        citations_block = "\n".join(
            f"  - {c.get('title', 'untitled')} ({c.get('url', '')})"
            for c in citations[:5]
        ) if citations else "None"

        entity_prompt = (
            "You are an Entity Resolution Engine. Your job is to classify how closely "
            "the entities in the EVIDENCE match the exact entity in the USER QUERY.\n\n"
            f'USER QUERY: "{original_query}"\n\n'
            f"EVIDENCE FOUND:\n{facts_block}\n\n"
            f"CITATIONS:\n{citations_block}\n\n"
            "INSTRUCTIONS:\n"
            "1. Identify the primary entity (person, paper, company, etc.) asked about in the query.\n"
            "2. Identify the entities actually discussed in the evidence.\n"
            "3. Classify the match level into one of three categories:\n"
            "   - 'EXACT': The evidence is unambiguously about the exact same entity. Minor spelling variations of the same confirmed entity are allowed.\n"
            "   - 'PARTIAL': The evidence discusses a similar-sounding name, a different person with the same surname, or a related but distinct entity. This means the query entity is UNKNOWN/UNVERIFIED.\n"
            "   - 'UNRELATED': The evidence discusses completely different entities.\n"
            "4. NEVER merge or assume partial matches are the same person. If the query asks for 'Mponda Katepwe' and the evidence is about 'Peter Mponda', that is a PARTIAL match, NOT an exact match.\n\n"
            "Return a JSON object:\n"
            "{\n"
            '  "match_level": "EXACT" | "PARTIAL" | "UNRELATED",\n'
            '  "entities_queried": ["exact entities from the query"],\n'
            '  "entities_found": ["what the evidence actually references"],\n'
            '  "reasoning": "brief explanation of why this match level was chosen"\n'
            "}\n"
            "Return ONLY the JSON object."
        )

        try:
            raw = await self._call_llm(entity_prompt, max_tokens=400, temperature=0.0)
            if "```" in raw:
                raw = raw.split("```")[1].split("```")[0].strip()
                if raw.startswith("json"):
                    raw = raw[4:].strip()
            result = json.loads(raw)
            if isinstance(result, dict) and "match_level" in result:
                return result
        except Exception as e:
            logger.error(f"Entity alignment check failed: {e}")

        # Fail-open: assume exact match if check fails
        return {"match_level": "EXACT", "entities_queried": [], "entities_found": [], "reasoning": ""}

    async def synthesize(
        self,
        original_prompt: str,
        format_type: str,
        tone: str,
        max_words: int,
        verified_facts: List[dict],
        corrections: List[dict],
        citations: List[dict],
        arbitration_confidence: float,
    ) -> str:
        """
        Generate polished, truth-grounded content.

        Args:
            original_prompt: The user's original content request
            format_type: essay, summary, bullet_points, report, answer
            tone: professional, casual, academic
            max_words: Target word count
            verified_facts: List of {fact, source, reliability} dicts
            corrections: List of {wrong_claim, correct_fact, source} dicts
            citations: List of {url, title, snippet} dicts
            arbitration_confidence: Overall confidence score

        Returns:
            The synthesized content string.
        """
        # ============================================================
        # ANTI-FABRICATION GUARD: Filter out tangentially related facts
        # ============================================================
        if verified_facts:
            verified_facts = await self.check_evidence_relevance(
                original_prompt, verified_facts
            )

        # ============================================================
        # INSUFFICIENT EVIDENCE CHECK
        # If after relevance filtering we have no direct facts AND
        # no corrections, the honest answer is "I don't know."
        # ============================================================
        if not verified_facts and not corrections:
            return self._honest_insufficient_response(original_prompt, format_type)

        # Build the ground truth section
        facts_text = ""
        if verified_facts:
            facts_lines = []
            for f in verified_facts:
                source = f.get("source", "verified source")
                facts_lines.append(f"  • {f['fact']} (Source: {source})")
            facts_text = "VERIFIED GROUND TRUTH (you MUST use these facts):\n" + "\n".join(facts_lines)

        # Build the corrections section
        corrections_text = ""
        if corrections:
            corr_lines = []
            for c in corrections:
                corr_lines.append(
                    f"  WRONG: \"{c['wrong_claim']}\"\n"
                    f"  CORRECT: \"{c['correct_fact']}\" (Source: {c.get('source', 'web')})"
                )
            corrections_text = (
                "\nCRITICAL CORRECTIONS (the AI models got these wrong — you MUST use the corrected facts):\n"
                + "\n".join(corr_lines)
            )

        # Build citations reference
        citations_text = ""
        if citations:
            cite_lines = [f"  [{i+1}] {c['title']} — {c['url']}" for i, c in enumerate(citations[:5])]
            citations_text = "\nAVAILABLE SOURCES (reference these naturally in your writing):\n" + "\n".join(cite_lines)

        # Format and tone instructions
        format_inst = FORMAT_INSTRUCTIONS.get(format_type, FORMAT_INSTRUCTIONS["essay"])
        tone_inst = TONE_INSTRUCTIONS.get(tone, TONE_INSTRUCTIONS["professional"])

        # Confidence guidance
        if arbitration_confidence >= 0.8:
            confidence_inst = "Write with high confidence. The facts are well-verified."
        elif arbitration_confidence >= 0.5:
            confidence_inst = "Write with moderate confidence. Use phrases like 'according to available sources' where appropriate."
        else:
            confidence_inst = (
                "Write cautiously. Use hedging language like 'reports suggest', "
                "'based on available information'. Acknowledge uncertainty where it exists."
            )

        synthesis_prompt = f"""You are Groundr's Content Engine — a writer that produces factually accurate, 
beautifully written content. You have access to verified facts that have been 
cross-checked against multiple AI models and real-time web sources.

USER REQUEST: "{original_prompt}"

FORMAT: {format_inst}
TONE: {tone_inst}
TARGET LENGTH: approximately {max_words} words
CONFIDENCE: {confidence_inst}

{facts_text}
{corrections_text}
{citations_text}

CRITICAL RULES — READ CAREFULLY:
1. Use ONLY the verified facts listed above. Do NOT invent, assume, or extrapolate additional facts.
2. If corrections were provided, use the CORRECTED version, never the wrong one.
3. Write naturally — do not mention "Groundr", "arbitration", "models", or "verification".
4. Reference sources naturally where it adds credibility (e.g., "According to the White House...").
5. Stay within the target word count (±20%).
6. Make the content engaging and well-crafted.

ANTI-HALLUCINATION RULES — THESE OVERRIDE EVERYTHING:
7. Do NOT fabricate citations. Only reference sources listed above.
8. Do NOT invent paper titles, author names, publication dates, or institutional affiliations.
9. Do NOT stitch together tangentially related facts into a false narrative. If the facts 
   don't directly address the user's request, say so explicitly.
10. It is BETTER to write a shorter, honest piece than a longer fabricated one.
11. If the verified facts only partially answer the request, clearly state what IS known and 
    what REMAINS UNKNOWN. Do NOT fill gaps with plausible-sounding claims.
12. Never present something as "established research" or "studies show" unless a specific 
    source is provided in the verified facts above.
13. NO LOGICAL CONTRADICTIONS: Ensure your final output is logically consistent. If the provided facts 
    contradict each other (e.g., "He ran twice before winning" vs "He did not run before winning"), 
    state that the sources disagree or are unclear, instead of presenting a contradiction as fact.

Write the content now:"""

        try:
            content = await self._call_llm(synthesis_prompt, max_tokens=2048, temperature=0.3)
            return content.strip()
        except Exception as e:
            logger.error(f"Content synthesis failed: {e}")
            # Fallback: return a basic compilation of facts
            return self._fallback_synthesis(original_prompt, verified_facts, corrections, format_type)

    # ------------------------------------------------------------------
    # Honest "I Don't Know" Responses
    # ------------------------------------------------------------------

    @staticmethod
    def _honest_insufficient_response(prompt: str, format_type: str) -> str:
        """
        Generate an honest response when there is insufficient verified
        evidence to answer the user's request.

        This is the anti-fabrication safety net. Instead of inventing
        coherent-sounding content from nothing, we say clearly:
        "We checked, and we don't have enough to answer this."
        """
        if format_type == "answer":
            return (
                f"Groundr was unable to find sufficient verified information to answer "
                f"this request. Multiple AI models were consulted and real-time web "
                f"sources were searched, but no authoritative evidence directly addressing "
                f"the query was found. This could mean the topic is too niche, too recent, "
                f"or the specific claim does not exist in public records."
            )

        return (
            f"After consulting multiple AI models and searching real-time web sources, "
            f"Groundr was unable to find sufficient verified information to generate "
            f"reliable content for this request.\n\n"
            f"What we searched for:\n"
            f"  • The query was submitted to multiple frontier AI models for cross-referencing.\n"
            f"  • Real-time web evidence was gathered via authoritative search APIs.\n"
            f"  • No high-confidence, directly relevant sources were found.\n\n"
            f"Why this matters:\n"
            f"Rather than fabricating plausible-sounding content from tangentially related "
            f"sources, Groundr chooses to be transparent. A confident-sounding but "
            f"unverifiable answer is more dangerous than an honest \"insufficient data\" response.\n\n"
            f"Possible reasons:\n"
            f"  • The topic may be too niche or specialized for current web sources.\n"
            f"  • The specific claim or entity may not exist in public records.\n"
            f"  • The information may be too recent to have been indexed.\n\n"
            f"Recommendation: Try rephrasing your query, or consult domain-specific "
            f"databases or experts for this topic."
        )

    # ------------------------------------------------------------------
    # LLM Provider Calls (reuses HumanSummarizer pattern)
    # ------------------------------------------------------------------

    async def _call_llm(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.5) -> str:
        """Route to the selected provider."""
        if self._provider == "groq":
            return await self._call_groq(prompt, max_tokens, temperature)
        elif self._provider == "gemini":
            return await self._call_gemini(prompt, max_tokens, temperature)
        elif self._provider == "openai":
            return await self._call_openai(prompt, max_tokens, temperature)
        elif self._provider == "anthropic":
            return await self._call_anthropic(prompt, max_tokens, temperature)
        raise RuntimeError("No LLM provider available for content synthesis")

    async def _call_groq(self, prompt: str, max_tokens: int, temperature: float) -> str:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self._model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

    async def _call_gemini(self, prompt: str, max_tokens: int, temperature: float) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:generateContent?key={self._api_key}"
        )
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
            })
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

    async def _call_openai(self, prompt: str, max_tokens: int, temperature: float) -> str:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self._model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

    async def _call_anthropic(self, prompt: str, max_tokens: int, temperature: float) -> str:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self._api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self._model,
                    "max_tokens": max_tokens,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            return resp.json()["content"][0]["text"].strip()

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------

    @staticmethod
    def _fallback_synthesis(
        prompt: str,
        verified_facts: List[dict],
        corrections: List[dict],
        format_type: str,
    ) -> str:
        """Deterministic fallback when LLM synthesis fails."""
        parts = [f"Regarding: {prompt}\n"]

        if corrections:
            parts.append("Important corrections:")
            for c in corrections:
                parts.append(f"  • {c['correct_fact']} (Source: {c.get('source', 'web')})")
            parts.append("")

        if verified_facts:
            parts.append("Verified information:")
            for f in verified_facts:
                parts.append(f"  • {f['fact']}")

        return "\n".join(parts)


# Singleton
content_synthesizer = ContentSynthesizer()
