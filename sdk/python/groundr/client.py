"""
Groundr Python SDK.

Minimal, dependency-light client: `httpx` only. Designed for backend code
that calls Groundr when a user hits "Verify" in your product.

Example:

    from groundr import GroundrClient

    client = GroundrClient(base_url="https://api.groundr.ai", api_key="...")
    verdict = client.verify(
        query="What is the EU VAT rate?",
        outputs=[
            {"model": "gpt-4", "provider": "openai", "claim": "EU VAT is 16%.", "confidence": 0.9},
            {"model": "claude-3", "provider": "anthropic", "claim": "EU VAT is 15%.", "confidence": 0.85},
        ],
        domain="pricing",
        mode="balanced",
    )

    if verdict["recommended_action"] in ("BLOCK", "HUMAN_REVIEW"):
        # show a Verify panel, or escalate to a human reviewer
        ...
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import httpx


class GroundrError(RuntimeError):
    pass


@dataclass
class VerifyResult:
    run_id: str
    safe_to_display: bool
    risk_level: str
    recommended_action: str
    payload: dict[str, Any]


class GroundrClient:
    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        timeout_seconds: float = 30.0,
        byok: Optional[dict[str, str]] = None,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._byok = byok or {}

    # ---- HTTP helpers -----------------------------------------------------

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self._api_key:
            headers["X-API-Key"] = self._api_key
        mapping = {
            "openai": "X-BYOK-OpenAI",
            "anthropic": "X-BYOK-Anthropic",
            "google": "X-BYOK-Google",
            "xai": "X-BYOK-XAI",
            "brave": "X-BYOK-Brave",
            "goggles": "X-BYOK-Goggles",
        }
        for provider, header in mapping.items():
            value = self._byok.get(provider)
            if value:
                headers[header] = value
        return headers

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base}{path}"
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(url, json=body, headers=self._headers())
        if resp.status_code >= 400:
            raise GroundrError(f"{resp.status_code}: {resp.text}")
        return resp.json()

    def _get(self, path: str) -> dict[str, Any]:
        url = f"{self._base}{path}"
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.get(url, headers=self._headers())
        if resp.status_code >= 400:
            raise GroundrError(f"{resp.status_code}: {resp.text}")
        return resp.json()

    # ---- Public API -------------------------------------------------------

    def verify(
        self,
        *,
        query: Optional[str] = None,
        outputs: list[dict[str, Any]],
        domain: str = "general",
        mode: str = "balanced",
        domain_risk_class: Optional[str] = None,
        tenant_id: Optional[str] = None,
        allow_escalation: bool = True,
        policy_overrides: Optional[dict[str, Any]] = None,
    ) -> VerifyResult:
        body: dict[str, Any] = {
            "query": query,
            "outputs": outputs,
            "domain": domain,
            "mode": mode,
            "allow_escalation": allow_escalation,
        }
        if domain_risk_class:
            body["domain_risk_class"] = domain_risk_class
        if tenant_id:
            body["tenant_id"] = tenant_id
        if policy_overrides:
            body["policy_overrides"] = policy_overrides

        payload = self._post("/v1/verify", body)
        return VerifyResult(
            run_id=payload["run_id"],
            safe_to_display=payload["safe_to_display"],
            risk_level=payload["risk_level"],
            recommended_action=payload["recommended_action"],
            payload=payload,
        )

    def record_override(self, run_id: str, user_action_taken: str) -> dict[str, Any]:
        return self._post(f"/v1/verify/{run_id}/override", {"user_action_taken": user_action_taken})

    def kpis(self, since_days: int = 30) -> dict[str, Any]:
        return self._get(f"/v1/kpis?since_days={since_days}")

    def audit_bundle(self, tenant_id: str, since_days: int = 30) -> dict[str, Any]:
        return self._get(f"/v1/audit/{tenant_id}?since_days={since_days}")

    def health(self) -> dict[str, Any]:
        return self._get("/v1/health")
