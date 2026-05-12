# Groundr Python SDK (v1)

Thin client for the Groundr `/v1/verify` contract. Send a user question and
your AI's draft answer; receive a structured trust verdict with a clear
`recommended_action` your product can enforce.

## Install

```bash
pip install -e ./sdk/python
```

## Quick start

```python
from groundr import GroundrClient

client = GroundrClient(base_url="https://api.groundr.ai", api_key="your-key")

result = client.verify(
    query="Does the EU Pro plan include feature X?",
    outputs=[
        {"model": "gpt-4o",   "provider": "openai",    "claim": "Yes, it is included.",    "confidence": 0.9},
        {"model": "claude",   "provider": "anthropic", "claim": "No, it is not included.", "confidence": 0.85},
    ],
    domain="policy",
    mode="balanced",
)

if result.recommended_action in ("BLOCK", "HUMAN_REVIEW"):
    # show the user a Verify panel, or escalate to a reviewer
    ...
```

## BYOK

```python
client = GroundrClient(
    base_url="https://api.groundr.ai",
    api_key="your-key",
    byok={
        "openai": "sk-...",
        "anthropic": "sk-ant-...",
        "brave": "brave-...",
        "goggles": "https://my-allowlist.goggles",
    },
)
```

## Recording the user's action

Groundr's trust metric "override rate" needs feedback. Call this after the user acts:

```python
client.record_override(result.run_id, user_action_taken="SHOW_WITH_WARNING")
```
