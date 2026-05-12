# @groundr/sdk (TypeScript)

Thin client for the Groundr `/v1/verify` contract.

## Install

```bash
npm install @groundr/sdk
```

## Quick start

```ts
import { GroundrClient } from "@groundr/sdk";

const client = new GroundrClient({
  baseUrl: "https://api.groundr.ai",
  apiKey: process.env.GROUNDR_API_KEY!,
});

const verdict = await client.verify({
  query: "Does the EU Pro plan include feature X?",
  outputs: [
    { model: "gpt-4o", provider: "openai", claim: "Yes.", confidence: 0.9 },
    { model: "claude", provider: "anthropic", claim: "No.", confidence: 0.85 },
  ],
  domain: "policy",
  mode: "balanced",
});

if (verdict.recommended_action === "BLOCK" || verdict.recommended_action === "HUMAN_REVIEW") {
  // show a Verify panel or escalate
}
```

## Reference Verify button integration

See [`examples/verify-button.tsx`](./examples/verify-button.tsx) for a minimal React component that calls the SDK and renders the verdict panel with `recommended_action`, `warnings`, and `uncertainty.notes`.
