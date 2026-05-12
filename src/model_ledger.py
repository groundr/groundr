"""
Groundr Model Performance Ledger + Export Guard.

This module owns two schemas:

1. `InternalModelPerformance` — full visibility for routing, arbitration,
   and internal analytics. Includes relative rank and peer comparison.
2. `ExternalModelReport` — sanitized output produced *only* by the
   `build_external_report` function (the Provider Report Builder). Cannot
   contain rankings, peer identifiers, or competitor names.

The export guard rejects any attempt to place restricted field names into
the external payload, enforcing the neutrality rule in code, not just
policy. The CI check is in `tests/test_model_isolation.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from api.database import ModelPerformanceRecord
from .verify_schemas import (
    AtomicClaim,
    AtomVerdict,
    EvidenceSnippet,
    EvidenceStatus,
    ModelOutput,
    NLILabel,
)


# ---------------------------------------------------------------------------
# Internal schema (never exposed)
# ---------------------------------------------------------------------------

class InternalModelPerformance(BaseModel):
    """Full internal record — used for routing and arbitration."""
    model_config = ConfigDict(protected_namespaces=())

    provider: str
    model_name: str
    model_version: str = ""
    domain: str
    atom_type: str
    wins: int = 0
    losses: int = 0
    entailments: int = 0
    contradictions_tier1: int = 0
    outdated_hits: int = 0
    fabricated_sources: int = 0
    sample_count: int = 0
    calibration_score: float = 0.0
    reputation_score: float = 0.5
    reputation_trend: float = 0.0
    numeric_rank: Optional[int] = None
    overall_rank: Optional[int] = None


# ---------------------------------------------------------------------------
# External schema (provider-facing, sanitized)
# ---------------------------------------------------------------------------

# Allow-list of fields that may appear in any outward provider payload.
# Additions MUST be reviewed by governance — see tests/test_model_isolation.py.
EXTERNAL_FIELD_ALLOWLIST = frozenset({
    "model",
    "reporting_period",
    "performance_summary",
    "strengths",
    "weaknesses",
    "alignment_with_verified_outcomes",
    "recommendations",
    "failure_clusters",
    "calibration_note",
    "disclaimer",
})

# Field names explicitly forbidden in outward payloads.
EXTERNAL_FIELD_DENYLIST = frozenset({
    "relative_position", "numeric_rank", "overall_rank",
    "peer_comparison", "ranked_against", "competitor",
    "other_models", "ranking", "rank",
})


class ExportGuardError(RuntimeError):
    """Raised when a provider-facing payload contains forbidden fields."""


def _walk_keys(obj: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(k)
            keys.extend(_walk_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.extend(_walk_keys(item))
    return keys


def _walk_text_values(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(_walk_text_values(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_walk_text_values(v))
    elif isinstance(obj, str):
        out.append(obj)
    return out


def export_guard_check(payload: dict, known_peers: Optional[set[str]] = None) -> None:
    """Raise ExportGuardError if payload contains forbidden content."""
    # 1. Top-level field names must be on the allow-list.
    for k in payload.keys():
        if k not in EXTERNAL_FIELD_ALLOWLIST:
            raise ExportGuardError(f"disallowed_top_level_field:{k}")
    # 2. No nested field name may be on the deny-list.
    for k in _walk_keys(payload):
        if k in EXTERNAL_FIELD_DENYLIST:
            raise ExportGuardError(f"disallowed_field_anywhere:{k}")
    # 3. No text value may mention a named peer model.
    if known_peers:
        hay = "\n".join(_walk_text_values(payload)).lower()
        for peer in known_peers:
            if peer and peer.lower() in hay:
                raise ExportGuardError(f"peer_model_mentioned:{peer}")


# ---------------------------------------------------------------------------
# Ledger updates from verification runs
# ---------------------------------------------------------------------------

@dataclass
class LedgerDelta:
    provider: str
    model_name: str
    model_version: str
    domain: str
    atom_type: str
    wins: int = 0
    losses: int = 0
    entailments: int = 0
    contradictions_tier1: int = 0
    outdated_hits: int = 0
    fabricated_sources: int = 0
    sample_count: int = 0
    confidence_pairs: list[tuple[float, bool]] = field(default_factory=list)


def compute_deltas(
    outputs: list[ModelOutput],
    atoms: list[AtomicClaim],
    atom_verdicts: list[AtomVerdict],
    evidence_by_atom: dict[str, list[EvidenceSnippet]],
    domain: str,
) -> list[LedgerDelta]:
    """
    Derive a performance delta per (provider, model, atom_type) from a run.
    No raw prompts or user data are included.
    """
    by_key: dict[tuple[str, str, str, str], LedgerDelta] = {}

    for model_output in outputs:
        provider = (model_output.provider or model_output.model.split("-")[0] or "unknown").lower()
        model_name = model_output.model
        model_version = ""
        for atom, verdict in zip(atoms, atom_verdicts):
            if model_name not in atom.source_models:
                continue
            key = (provider, model_name, domain, atom.type.value)
            delta = by_key.setdefault(key, LedgerDelta(
                provider=provider, model_name=model_name, model_version=model_version,
                domain=domain, atom_type=atom.type.value,
            ))
            delta.sample_count += 1
            snippets = evidence_by_atom.get(atom.id, [])

            won = verdict.status in (EvidenceStatus.STRONGLY_SUPPORTED, EvidenceStatus.WEAKLY_SUPPORTED)
            if won:
                delta.wins += 1
            else:
                delta.losses += 1

            delta.entailments += sum(1 for s in snippets if s.nli_label == NLILabel.ENTAILMENT)
            delta.contradictions_tier1 += sum(
                1 for s in snippets
                if s.nli_label == NLILabel.CONTRADICTION and s.authority_tier.value in ("tier_1", "tier_2")
            )
            if verdict.status == EvidenceStatus.OUTDATED:
                delta.outdated_hits += 1

            # "Source fabrication" = model cited something Brave cannot corroborate.
            if model_output.cited_sources and not any(
                cs in (s.url or "") for cs in model_output.cited_sources for s in snippets
            ):
                delta.fabricated_sources += 1

            if model_output.confidence is not None:
                delta.confidence_pairs.append((model_output.confidence, won))

    return list(by_key.values())


def apply_deltas(db: Session, deltas: list[LedgerDelta]) -> None:
    for d in deltas:
        row = (
            db.query(ModelPerformanceRecord)
            .filter(
                ModelPerformanceRecord.provider == d.provider,
                ModelPerformanceRecord.model_name == d.model_name,
                ModelPerformanceRecord.model_version == d.model_version,
                ModelPerformanceRecord.domain == d.domain,
                ModelPerformanceRecord.atom_type == d.atom_type,
            )
            .first()
        )
        if row is None:
            row = ModelPerformanceRecord(
                provider=d.provider,
                model_name=d.model_name,
                model_version=d.model_version,
                domain=d.domain,
                atom_type=d.atom_type,
            )
            db.add(row)

        row.wins = (row.wins or 0) + d.wins
        row.losses = (row.losses or 0) + d.losses
        row.entailments = (row.entailments or 0) + d.entailments
        row.contradictions_tier1 = (row.contradictions_tier1 or 0) + d.contradictions_tier1
        row.outdated_hits = (row.outdated_hits or 0) + d.outdated_hits
        row.fabricated_sources = (row.fabricated_sources or 0) + d.fabricated_sources
        row.sample_count = (row.sample_count or 0) + d.sample_count

        # Reputation = win_rate with smoothing; trend is EWMA of recent deltas.
        total = max(1, row.wins + row.losses)
        new_rep = row.wins / total
        old_rep = row.reputation_score or 0.5
        row.reputation_trend = round(0.5 * (new_rep - old_rep) + 0.5 * (row.reputation_trend or 0.0), 4)
        row.reputation_score = round(new_rep, 4)

        # Calibration = inverse of |mean confidence − empirical correctness|.
        if d.confidence_pairs:
            mean_conf = sum(c for c, _ in d.confidence_pairs) / len(d.confidence_pairs)
            correct = sum(1 for _, w in d.confidence_pairs if w) / len(d.confidence_pairs)
            row.calibration_score = round(1.0 - abs(mean_conf - correct), 4)

        row.last_updated = datetime.now(timezone.utc)
    db.commit()


# ---------------------------------------------------------------------------
# Building internal + external views
# ---------------------------------------------------------------------------

def load_internal_for_provider(
    db: Session, provider: str
) -> list[InternalModelPerformance]:
    rows = (
        db.query(ModelPerformanceRecord)
        .filter(ModelPerformanceRecord.provider == provider)
        .all()
    )
    internal: list[InternalModelPerformance] = []
    for r in rows:
        internal.append(InternalModelPerformance(
            provider=r.provider,
            model_name=r.model_name,
            model_version=r.model_version or "",
            domain=r.domain,
            atom_type=r.atom_type,
            wins=r.wins or 0,
            losses=r.losses or 0,
            entailments=r.entailments or 0,
            contradictions_tier1=r.contradictions_tier1 or 0,
            outdated_hits=r.outdated_hits or 0,
            fabricated_sources=r.fabricated_sources or 0,
            sample_count=r.sample_count or 0,
            calibration_score=r.calibration_score or 0.0,
            reputation_score=r.reputation_score or 0.5,
            reputation_trend=r.reputation_trend or 0.0,
        ))
    return internal


def _top_domains_by_reputation(
    internal: list[InternalModelPerformance], descending: bool, limit: int = 3
) -> list[str]:
    by_domain: dict[str, list[float]] = {}
    for row in internal:
        by_domain.setdefault(row.domain, []).append(row.reputation_score)
    averaged = {d: sum(v) / len(v) for d, v in by_domain.items() if v}
    sorted_domains = sorted(averaged.items(), key=lambda kv: kv[1], reverse=descending)
    return [d for d, _ in sorted_domains[:limit]]


def build_external_report(
    db: Session,
    provider: str,
    known_peers: Optional[set[str]] = None,
) -> dict:
    """
    Produce the ONLY provider-facing shape. Passes through export_guard_check
    so a misconfiguration cannot leak comparative fields.
    """
    internal = load_internal_for_provider(db, provider)
    if not internal:
        payload = {
            "model": provider,
            "reporting_period": datetime.now(timezone.utc).strftime("%Y-%m"),
            "performance_summary": {
                "strengths": [],
                "weaknesses": [],
                "alignment_with_verified_outcomes": 0.0,
            },
            "recommendations": ["insufficient data for this period"],
            "disclaimer": (
                "Aggregated, anonymized feedback from Groundr verification runs. "
                "No tenant data, prompts, or comparisons with other providers are included."
            ),
        }
        export_guard_check(payload, known_peers=known_peers)
        return payload

    # Strengths / weaknesses are expressed ONLY as self-relative statements.
    strengths = _top_domains_by_reputation(internal, descending=True, limit=3)
    weaknesses = _top_domains_by_reputation(internal, descending=False, limit=3)

    total_samples = sum(r.sample_count for r in internal) or 1
    weighted_alignment = sum(r.reputation_score * r.sample_count for r in internal) / total_samples

    failure_clusters: list[dict] = []
    # Pick worst-performing (domain, atom_type) buckets.
    ranked = sorted(internal, key=lambda r: r.reputation_score)[:3]
    for r in ranked:
        failure_clusters.append({
            "domain": r.domain,
            "atom_type": r.atom_type,
            "observed_issue": _classify_issue(r),
            "sample_count": r.sample_count,
        })

    recommendations = _recommendations_from(internal)

    mean_calibration = sum(r.calibration_score for r in internal) / max(len(internal), 1)
    calibration_note = (
        "confidence is well calibrated against verified outcomes"
        if mean_calibration >= 0.8
        else "confidence does not align with verified outcomes; consider recalibration"
    )

    payload = {
        "model": provider,
        "reporting_period": datetime.now(timezone.utc).strftime("%Y-%m"),
        "performance_summary": {
            "strengths": strengths,
            "weaknesses": weaknesses,
            "alignment_with_verified_outcomes": round(weighted_alignment, 4),
        },
        "failure_clusters": failure_clusters,
        "calibration_note": calibration_note,
        "recommendations": recommendations,
        "disclaimer": (
            "Aggregated, anonymized feedback from Groundr verification runs. "
            "No tenant data, prompts, or comparisons with other providers are included."
        ),
    }
    export_guard_check(payload, known_peers=known_peers)
    return payload


def _classify_issue(row: InternalModelPerformance) -> str:
    if row.outdated_hits > row.sample_count * 0.3:
        return "frequent reliance on outdated evidence"
    if row.contradictions_tier1 > row.sample_count * 0.2:
        return "contradicted by high-authority sources"
    if row.fabricated_sources > 0:
        return "cited sources could not be corroborated"
    if row.calibration_score < 0.5:
        return "confidence miscalibration"
    return "below-average reputation for this domain"


def _recommendations_from(internal: list[InternalModelPerformance]) -> list[str]:
    recs: list[str] = []
    if any(r.fabricated_sources > 0 for r in internal):
        recs.append("review source-grounding prompts; some citations could not be corroborated")
    if any(r.outdated_hits > 0 for r in internal):
        recs.append("increase reliance on recent sources in time-sensitive domains")
    if any(r.contradictions_tier1 > 0 for r in internal):
        recs.append("reduce overconfidence on claims where authoritative sources disagree")
    if any(r.calibration_score < 0.5 for r in internal):
        recs.append("recalibrate confidence estimates against verified outcomes")
    if not recs:
        recs.append("no urgent issues detected this period")
    return recs


__all__ = [
    "InternalModelPerformance",
    "ExportGuardError",
    "EXTERNAL_FIELD_ALLOWLIST",
    "EXTERNAL_FIELD_DENYLIST",
    "export_guard_check",
    "LedgerDelta",
    "compute_deltas",
    "apply_deltas",
    "load_internal_for_provider",
    "build_external_report",
]
