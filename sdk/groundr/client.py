"""
Groundr Python SDK — Client implementation.

A clean, minimal SDK that wraps the Groundr REST API.
Supports sync and async usage via httpx.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import httpx


class GroundrError(Exception):
    """Raised when the Groundr API returns an error."""
    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"Groundr API error ({status_code}): {detail}")


@dataclass
class VerifyResult:
    """Result of a verification call."""
    safe_to_display: bool = False
    risk_level: str = "UNKNOWN"
    recommended_action: str = "HUMAN_REVIEW"
    confidence_score: float = 0.0
    consensus_claim: str = ""
    warnings: List[str] = field(default_factory=list)
    atoms: List[dict] = field(default_factory=list)
    evidence: List[dict] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerateResult:
    """Result of a content generation call."""
    content: str = ""
    format: str = "answer"
    grounding_status: str = "unknown"
    corrections_made: List[dict] = field(default_factory=list)
    confidence_score: float = 0.0
    models_consulted: int = 0
    sources_used: int = 0
    citations: List[dict] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionVerdict:
    """Result of an agent action verification."""
    safe: bool = False
    risk_level: str = "UNKNOWN"
    recommended_action: str = "HUMAN_REVIEW"
    confidence_score: float = 0.0
    blocking_reasons: List[str] = field(default_factory=list)
    verified_claims: List[dict] = field(default_factory=list)
    unverified_claims: List[str] = field(default_factory=list)
    agent_trust: Dict[str, Any] = field(default_factory=dict)
    financial_exposure: Optional[float] = None
    raw: Dict[str, Any] = field(default_factory=dict)


class Groundr:
    """
    Groundr SDK client.

    Usage:
        g = Groundr(api_key="rnp_...")
        result = g.verify("The Earth is flat")
        print(result.safe_to_display)  # False
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://groundr.io",
        timeout: float = 30.0,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._headers = {
            "X-API-Key": api_key,
            "Content-Type": "application/json",
        }

    # ------------------------------------------------------------------
    # Verify
    # ------------------------------------------------------------------

    def verify(
        self,
        claim: str,
        model: str = "user-provided",
        domain: str = "general",
        mode: str = "balanced",
        confidence: Optional[float] = None,
    ) -> VerifyResult:
        """
        Verify a single claim against multiple models and web evidence.

        Args:
            claim: The text to verify
            model: Identifier for the source model
            domain: Domain context (health, finance, legal, general, etc.)
            mode: Verification depth (fast, balanced, deep)
            confidence: Optional confidence score from the source model
        """
        payload = {
            "query": claim,
            "domain": domain,
            "mode": mode,
            "outputs": [
                {
                    "model": model,
                    "claim": claim,
                    "confidence": confidence or 0.8,
                }
            ],
        }

        data = self._post("/v1/verify", payload)

        return VerifyResult(
            safe_to_display=data.get("safe_to_display", False),
            risk_level=data.get("risk_level", "UNKNOWN"),
            recommended_action=data.get("recommended_action", "HUMAN_REVIEW"),
            confidence_score=data.get("confidence_score", 0.0),
            consensus_claim=data.get("consensus_claim", ""),
            warnings=data.get("warnings", []),
            atoms=data.get("atoms", []),
            evidence=data.get("evidence", []),
            raw=data,
        )

    def verify_outputs(
        self,
        query: str,
        outputs: List[Dict[str, Any]],
        domain: str = "general",
        mode: str = "balanced",
    ) -> VerifyResult:
        """
        Verify multiple model outputs against each other and web evidence.

        Args:
            query: The original question
            outputs: List of {"model": str, "claim": str, "confidence": float}
            domain: Domain context
            mode: Verification depth
        """
        payload = {
            "query": query,
            "domain": domain,
            "mode": mode,
            "outputs": outputs,
        }

        data = self._post("/v1/verify", payload)

        return VerifyResult(
            safe_to_display=data.get("safe_to_display", False),
            risk_level=data.get("risk_level", "UNKNOWN"),
            recommended_action=data.get("recommended_action", "HUMAN_REVIEW"),
            confidence_score=data.get("confidence_score", 0.0),
            consensus_claim=data.get("consensus_claim", ""),
            warnings=data.get("warnings", []),
            atoms=data.get("atoms", []),
            evidence=data.get("evidence", []),
            raw=data,
        )

    # ------------------------------------------------------------------
    # Generate
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        format: str = "answer",
        tone: str = "professional",
        domain: str = "general",
        max_words: int = 300,
    ) -> GenerateResult:
        """
        Generate truth-grounded content. Hallucinations are automatically
        detected and corrected before the content reaches you.

        Args:
            prompt: What to write about
            format: essay, summary, bullet_points, report, answer
            tone: professional, casual, academic
            domain: Domain context for verification strictness
            max_words: Target word count
        """
        payload = {
            "prompt": prompt,
            "format": format,
            "tone": tone,
            "domain": domain,
            "max_words": max_words,
        }

        data = self._post("/generate", payload)

        return GenerateResult(
            content=data.get("content", ""),
            format=data.get("format", format),
            grounding_status=data.get("grounding_status", "unknown"),
            corrections_made=data.get("corrections_made", []),
            confidence_score=data.get("confidence_score", 0.0),
            models_consulted=data.get("models_consulted", 0),
            sources_used=data.get("sources_used", 0),
            citations=data.get("citations", []),
            raw=data,
        )

    # ------------------------------------------------------------------
    # Agent Action Gating
    # ------------------------------------------------------------------

    def gate_action(
        self,
        agent: str,
        action: str,
        domain: str = "general",
        reasoning: str = "",
        claims: Optional[List[str]] = None,
        amount: Optional[float] = None,
        **action_params,
    ) -> ActionVerdict:
        """
        Verify whether an AI agent's intended action is safe to execute.

        Args:
            agent: Unique agent identifier
            action: What the agent wants to do (e.g., "refund_customer")
            domain: Domain context
            reasoning: The agent's reasoning for this action
            claims: Supporting claims the agent believes justify the action
            amount: Financial amount involved (if any)
            **action_params: Additional action parameters
        """
        params = dict(action_params)
        if amount is not None:
            params["amount"] = amount

        supporting = []
        if claims:
            supporting = [{"claim": c, "confidence": 0.8} for c in claims]

        payload = {
            "agent_id": agent,
            "intended_action": action,
            "action_parameters": params,
            "reasoning": reasoning,
            "supporting_claims": supporting,
            "domain": domain,
        }

        data = self._post("/agents/verify-action", payload)

        return ActionVerdict(
            safe=data.get("safe_to_execute", False),
            risk_level=data.get("risk_level", "UNKNOWN"),
            recommended_action=data.get("recommended_action", "HUMAN_REVIEW"),
            confidence_score=data.get("confidence_score", 0.0),
            blocking_reasons=data.get("blocking_reasons", []),
            verified_claims=data.get("verified_claims", []),
            unverified_claims=data.get("unverified_claims", []),
            agent_trust=data.get("agent_trust", {}),
            financial_exposure=data.get("financial_exposure"),
            raw=data,
        )

    # ------------------------------------------------------------------
    # Reliability Intelligence
    # ------------------------------------------------------------------

    def model_reliability(self, provider: Optional[str] = None) -> List[dict]:
        """Get reliability profiles for all tracked models (or a specific provider)."""
        if provider:
            return self._get(f"/reliability/models/{provider}")
        return self._get("/reliability/models")

    def domain_leaderboard(self, domain: str) -> dict:
        """Get the model leaderboard for a specific domain."""
        return self._get(f"/reliability/domains/{domain}")

    def disagreement_hotspots(self, since_days: int = 30) -> List[dict]:
        """Get domains with the highest AI disagreement rates."""
        return self._get(f"/intelligence/hotspots?since_days={since_days}")

    # ------------------------------------------------------------------
    # HTTP Layer
    # ------------------------------------------------------------------

    def _post(self, path: str, payload: dict) -> dict:
        """Make a POST request to the Groundr API."""
        url = f"{self.base_url}{path}"
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload, headers=self._headers)
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                pass
            raise GroundrError(resp.status_code, detail)
        return resp.json()

    def _get(self, path: str) -> Union[dict, list]:
        """Make a GET request to the Groundr API."""
        url = f"{self.base_url}{path}"
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(url, headers=self._headers)
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                pass
            raise GroundrError(resp.status_code, detail)
        return resp.json()

    def __repr__(self) -> str:
        return f"Groundr(base_url='{self.base_url}')"
