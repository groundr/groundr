# Groundr Python SDK

Trust infrastructure for the AI economy.

## Install

```bash
pip install groundr
```

## Quick Start

```python
from groundr import Groundr

g = Groundr(api_key="rnp_your_key_here", base_url="https://your-groundr-instance.com")

# Verify a claim
result = g.verify("The capital of France is Paris")
print(result.safe_to_display)  # True
print(result.confidence_score)  # 0.95

# Generate fact-checked content
essay = g.generate("Write about quantum computing", format="essay", max_words=400)
print(essay.content)
print(essay.grounding_status)  # "verified" or "corrected"

# Gate an agent action
verdict = g.gate_action(
    agent="billing-bot",
    action="refund_customer",
    amount=500,
    claims=["Refund policy allows 30-day returns"],
    domain="finance"
)
if verdict.safe:
    execute_refund()
else:
    print(verdict.blocking_reasons)
```

## API Reference

### `Groundr.verify(claim, model, domain, mode, confidence)`
Verify a single claim against multiple AI models and web evidence.

### `Groundr.verify_outputs(query, outputs, domain, mode)`
Verify multiple model outputs against each other.

### `Groundr.generate(prompt, format, tone, domain, max_words)`
Generate truth-grounded content with automatic hallucination correction.

### `Groundr.gate_action(agent, action, domain, claims, amount)`
Verify whether an AI agent's intended action is safe to execute.

### `Groundr.model_reliability(provider)`
Get reliability profiles for tracked AI models.

### `Groundr.domain_leaderboard(domain)`
Get the model leaderboard for a specific domain.

### `Groundr.disagreement_hotspots(since_days)`
Get domains with the highest AI disagreement rates.

## License

MIT — impiy technologies
