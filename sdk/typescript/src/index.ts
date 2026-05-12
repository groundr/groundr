/**
 * Groundr TypeScript SDK — thin client over /v1/verify.
 *
 * Uses the built-in fetch API (Node 18+ / modern browsers).
 */

export type VerificationMode = "fast" | "balanced" | "deep";
export type DomainRiskClass = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
export type RiskLevel = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
export type RecommendedAction =
  | "SHOW"
  | "SHOW_WITH_WARNING"
  | "EDIT_SUGGESTED"
  | "HUMAN_REVIEW"
  | "BLOCK";

export interface ModelOutput {
  model: string;
  provider?: string;
  claim: string;
  confidence?: number;
  cited_sources?: string[];
}

export interface VerifyRequestBody {
  query?: string;
  domain?: string;
  domain_risk_class?: DomainRiskClass;
  outputs: ModelOutput[];
  mode?: VerificationMode;
  tenant_id?: string;
  allow_escalation?: boolean;
  policy_overrides?: Record<string, unknown>;
}

export interface VerifyResponse {
  schema_version: string;
  run_id: string;
  safe_to_display: boolean;
  risk_level: RiskLevel;
  recommended_action: RecommendedAction;
  confidence_score: number;
  consensus_claim: string;
  warnings: string[];
  failure_modes: Array<{ kind: string; description: string; severity: string; related_atom_ids: string[] }>;
  blocked_atoms: string[];
  edit_suggestions: Array<Record<string, unknown>>;
  atoms: Array<{ id: string; text: string; type: string; sensitivity: string; source_models: string[] }>;
  atom_verdicts: Array<Record<string, unknown>>;
  evidence: Array<Record<string, unknown>>;
  models_used: string[];
  policy: { version: string; rules_fired: string[]; domain_risk_class: DomainRiskClass; mode_used: VerificationMode; escalated: boolean; escalation_reason?: string | null };
  uncertainty: { disclaimer: string; notes: string[] };
  atomizer_version: string;
  latency_ms: number;
  cost_estimate_cents: number;
}

export interface GroundrClientOptions {
  baseUrl: string;
  apiKey?: string;
  timeoutMs?: number;
  byok?: {
    openai?: string;
    anthropic?: string;
    google?: string;
    xai?: string;
    brave?: string;
    goggles?: string;
  };
}

export class GroundrError extends Error {
  public readonly status?: number;
  public readonly body?: string;
  constructor(message: string, status?: number, body?: string) {
    super(message);
    this.status = status;
    this.body = body;
  }
}

export class GroundrClient {
  private readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;
  private readonly byok: NonNullable<GroundrClientOptions["byok"]>;

  constructor(options: GroundrClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/$/, "");
    this.apiKey = options.apiKey;
    this.timeoutMs = options.timeoutMs ?? 30_000;
    this.byok = options.byok ?? {};
  }

  private headers(): Record<string, string> {
    const h: Record<string, string> = { "Content-Type": "application/json", Accept: "application/json" };
    if (this.apiKey) h["X-API-Key"] = this.apiKey;
    if (this.byok.openai) h["X-BYOK-OpenAI"] = this.byok.openai;
    if (this.byok.anthropic) h["X-BYOK-Anthropic"] = this.byok.anthropic;
    if (this.byok.google) h["X-BYOK-Google"] = this.byok.google;
    if (this.byok.xai) h["X-BYOK-XAI"] = this.byok.xai;
    if (this.byok.brave) h["X-BYOK-Brave"] = this.byok.brave;
    if (this.byok.goggles) h["X-BYOK-Goggles"] = this.byok.goggles;
    return h;
  }

  private async request<T>(method: "GET" | "POST", path: string, body?: unknown): Promise<T> {
    const url = `${this.baseUrl}${path}`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const resp = await fetch(url, {
        method,
        headers: this.headers(),
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: controller.signal,
      });
      if (!resp.ok) {
        const text = await resp.text();
        throw new GroundrError(`Groundr ${method} ${path} failed`, resp.status, text);
      }
      return (await resp.json()) as T;
    } finally {
      clearTimeout(timer);
    }
  }

  verify(input: VerifyRequestBody): Promise<VerifyResponse> {
    return this.request<VerifyResponse>("POST", "/v1/verify", input);
  }

  recordOverride(runId: string, userActionTaken: string): Promise<{ run_id: string; user_action_taken: string; recorded: boolean }> {
    return this.request("POST", `/v1/verify/${encodeURIComponent(runId)}/override`, {
      user_action_taken: userActionTaken,
    });
  }

  kpis(sinceDays = 30): Promise<Record<string, unknown>> {
    return this.request("GET", `/v1/kpis?since_days=${sinceDays}`);
  }

  auditBundle(tenantId: string, sinceDays = 30): Promise<Record<string, unknown>> {
    return this.request("GET", `/v1/audit/${encodeURIComponent(tenantId)}?since_days=${sinceDays}`);
  }

  health(): Promise<Record<string, unknown>> {
    return this.request("GET", "/v1/health");
  }
}
