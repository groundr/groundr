"""
Groundr Uncertainty Helpers.

Guarantees every verdict carries visible uncertainty language. The engine
must never omit a disclaimer; this module centralizes the copy so policy
and legal teams only have to review one place.
"""

from __future__ import annotations

from typing import Iterable

from .verify_schemas import (
    AtomVerdict,
    EvidenceStatus,
    FailureMode,
    FailureModeKind,
    PolicyTrace,
    RecommendedAction,
    RiskLevel,
    UncertaintyBlock,
)


DISCLAIMER_BASE = (
    "Groundr reduces risk by arbitrating AI outputs and checking sources. "
    "It does not guarantee factual truth. Use the recommended action as guidance."
)

DISCLAIMER_HIGH_RISK = (
    "This answer is in a high-risk domain. Even when Groundr marks it safe, "
    "you remain responsible for human oversight of critical decisions."
)

DISCLAIMER_OUTAGE = (
    "External evidence could not be retrieved for this verification. "
    "The verdict was made under reduced information; review before acting."
)


def _note_for_status(status: EvidenceStatus) -> str:
    return {
        EvidenceStatus.STRONGLY_SUPPORTED: "",
        EvidenceStatus.WEAKLY_SUPPORTED: "limited corroboration from trusted sources",
        EvidenceStatus.CONFLICTING: "authoritative sources disagree",
        EvidenceStatus.UNSUPPORTED: "no supporting evidence found",
        EvidenceStatus.OUTDATED: "supporting evidence is outdated for this domain",
    }[status]


def build(
    risk_level: RiskLevel,
    recommended_action: RecommendedAction,
    atom_verdicts: Iterable[AtomVerdict],
    failure_modes: Iterable[FailureMode],
    policy: PolicyTrace,
) -> UncertaintyBlock:
    notes: list[str] = []

    if risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL):
        notes.append(DISCLAIMER_HIGH_RISK)

    if any(fm.kind == FailureModeKind.SEARCH_OUTAGE for fm in failure_modes):
        notes.append(DISCLAIMER_OUTAGE)

    status_counts: dict[EvidenceStatus, int] = {}
    for v in atom_verdicts:
        status_counts[v.status] = status_counts.get(v.status, 0) + 1
    for status, count in status_counts.items():
        note = _note_for_status(status)
        if note:
            notes.append(f"{count} atom(s): {note}.")

    if recommended_action == RecommendedAction.HUMAN_REVIEW:
        notes.append("A human reviewer should confirm this output before it is shown.")
    elif recommended_action == RecommendedAction.BLOCK:
        notes.append("Do not show this output to end users; the policy has blocked it.")
    elif recommended_action == RecommendedAction.EDIT_SUGGESTED:
        notes.append("Edit flagged atoms before showing this output.")

    if policy.rules_fired:
        notes.append(f"Policy version {policy.version} fired rules: {', '.join(policy.rules_fired)}.")

    return UncertaintyBlock(disclaimer=DISCLAIMER_BASE, notes=notes)


__all__ = ["build", "DISCLAIMER_BASE"]
