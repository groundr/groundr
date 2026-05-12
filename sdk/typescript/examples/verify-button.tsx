/**
 * Reference "Verify" button and panel.
 *
 * Drop this into any React app that has a GroundrClient already configured.
 * The host product owns the UX; Groundr only provides the structured
 * verdict driving what the panel says.
 */

import React, { useState } from "react";
import type { GroundrClient, ModelOutput, VerifyResponse, RecommendedAction } from "@groundr/sdk";

export interface VerifyButtonProps {
  client: GroundrClient;
  query: string;
  draftAnswer: string;
  alternativeAnswers?: ModelOutput[];
  domain?: string;
  onVerdict?: (verdict: VerifyResponse) => void;
}

const ACTION_COPY: Record<RecommendedAction, { label: string; tone: "safe" | "warn" | "danger" }> = {
  SHOW: { label: "Safe to show", tone: "safe" },
  SHOW_WITH_WARNING: { label: "Show with a warning", tone: "warn" },
  EDIT_SUGGESTED: { label: "Edit before showing", tone: "warn" },
  HUMAN_REVIEW: { label: "Send to human review", tone: "danger" },
  BLOCK: { label: "Do not show", tone: "danger" },
};

export function VerifyButton({
  client,
  query,
  draftAnswer,
  alternativeAnswers = [],
  domain = "general",
  onVerdict,
}: VerifyButtonProps) {
  const [loading, setLoading] = useState(false);
  const [verdict, setVerdict] = useState<VerifyResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleClick = async () => {
    setLoading(true);
    setError(null);
    try {
      const outputs: ModelOutput[] = [
        { model: "host-model", claim: draftAnswer, confidence: 0.85 },
        ...alternativeAnswers,
      ];
      const resp = await client.verify({ query, outputs, domain, mode: "balanced" });
      setVerdict(resp);
      onVerdict?.(resp);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="groundr-verify">
      <button onClick={handleClick} disabled={loading}>
        {loading ? "Verifying…" : "Verify"}
      </button>
      {error && <p role="alert">Verification failed: {error}</p>}
      {verdict && (
        <VerdictPanel verdict={verdict} onAction={(action) => client.recordOverride(verdict.run_id, action)} />
      )}
    </div>
  );
}

function VerdictPanel({
  verdict,
  onAction,
}: {
  verdict: VerifyResponse;
  onAction: (action: string) => void;
}) {
  const action = ACTION_COPY[verdict.recommended_action];
  return (
    <section className={`groundr-panel tone-${action.tone}`}>
      <h3>{action.label}</h3>
      <p className="groundr-disclaimer">{verdict.uncertainty.disclaimer}</p>

      {verdict.warnings.length > 0 && (
        <ul>
          {verdict.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      )}

      {verdict.uncertainty.notes.length > 0 && (
        <details>
          <summary>Details</summary>
          <ul>
            {verdict.uncertainty.notes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </details>
      )}

      <div className="groundr-actions">
        <button onClick={() => onAction("SHOW")}>I showed it</button>
        <button onClick={() => onAction("EDIT")}>I edited it</button>
        <button onClick={() => onAction("IGNORED")}>I ignored Groundr</button>
      </div>
    </section>
  );
}
