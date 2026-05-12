"""
Groundr NLI + Specialized Verifiers.

This module classifies a (claim, evidence_snippet) pair as entailment,
contradiction, or neutral. A generic lexical NLI baseline handles narrative
claims; specialized verifiers take precedence for numeric, temporal,
conditional, and entity atoms (the known NLI blind spots).

The baseline is deterministic and dependency-free so the pipeline works
offline. A hook (`set_nli_backend`) lets a real NLI model override the
baseline without any call-site changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

from .verify_schemas import AtomicClaim, AtomType, EvidenceSnippet, NLILabel


# ---------------------------------------------------------------------------
# Pluggable NLI backend
# ---------------------------------------------------------------------------

NLIBackend = Callable[[str, str], tuple[NLILabel, float]]
_current_backend: Optional[NLIBackend] = None


def set_nli_backend(backend: Optional[NLIBackend]) -> None:
    """Plug a real NLI model in production (e.g. a hosted HF endpoint)."""
    global _current_backend
    _current_backend = backend


# ---------------------------------------------------------------------------
# Helpers — numeric / temporal / conditional parsing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NumericValue:
    value: float
    unit: Optional[str]


_NUMERIC_RE = re.compile(
    r"(?P<num>-?\d{1,3}(?:[,\s]\d{3})*(?:\.\d+)?)\s*"
    r"(?P<unit>%|percent|usd|eur|gbp|kg|g|km|m|mph|bps|°c|°f)?",
    flags=re.IGNORECASE,
)

_UNIT_NORMALIZE = {
    "percent": "%",
    "eur": "EUR",
    "usd": "USD",
    "gbp": "GBP",
}


def _parse_numbers(text: str) -> list[NumericValue]:
    values: list[NumericValue] = []
    for m in _NUMERIC_RE.finditer(text):
        raw = m.group("num").replace(",", "").replace(" ", "")
        try:
            num = float(raw)
        except ValueError:
            continue
        unit_raw = (m.group("unit") or "").lower().strip() or None
        unit = _UNIT_NORMALIZE.get(unit_raw, unit_raw.upper() if unit_raw else None)
        values.append(NumericValue(value=num, unit=unit))
    return values


_DATE_RES = [
    re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"),
    re.compile(r"\b(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})\b"),
    re.compile(r"\b([A-Za-z]+)\s+(\d{1,2}),\s+(\d{4})\b"),
    re.compile(r"\b(\d{4})\b"),
]

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _parse_dates(text: str) -> list[datetime]:
    dates: list[datetime] = []
    # Full ISO
    for m in _DATE_RES[0].finditer(text):
        try:
            dates.append(datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass
    # "15 June 2024"
    for m in _DATE_RES[1].finditer(text):
        mon = _MONTHS.get(m.group(2).lower())
        if mon:
            try:
                dates.append(datetime(int(m.group(3)), mon, int(m.group(1))))
            except ValueError:
                pass
    # "June 15, 2024"
    for m in _DATE_RES[2].finditer(text):
        mon = _MONTHS.get(m.group(1).lower())
        if mon:
            try:
                dates.append(datetime(int(m.group(3)), mon, int(m.group(2))))
            except ValueError:
                pass
    # Bare 4-digit year
    if not dates:
        for m in _DATE_RES[3].finditer(text):
            year = int(m.group(1))
            if 1900 <= year <= 2100:
                dates.append(datetime(year, 1, 1))
    return dates


_CONDITIONAL_SPLIT_RE = re.compile(
    r"\b(if|when|unless|provided that|assuming|in case)\b(.+?)(?:,|\bthen\b)(.+)$",
    flags=re.IGNORECASE | re.DOTALL,
)


def _split_conditional(text: str) -> Optional[tuple[str, str]]:
    m = _CONDITIONAL_SPLIT_RE.search(text)
    if not m:
        return None
    premise = m.group(2).strip(" ,.")
    conclusion = m.group(3).strip(" ,.")
    if not premise or not conclusion:
        return None
    return premise, conclusion


def _token_set(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2}


# ---------------------------------------------------------------------------
# Specialized verifiers
# ---------------------------------------------------------------------------

def _verify_numeric(claim: str, evidence: str) -> Optional[tuple[NLILabel, float]]:
    c_nums = _parse_numbers(claim)
    e_nums = _parse_numbers(evidence)
    if not c_nums:
        return None
    if not e_nums:
        return NLILabel.NEUTRAL, 0.3

    # Evidence contradicts if it asserts a different value for the same unit,
    # within the same order of magnitude, outside a 1% tolerance.
    for c in c_nums:
        matching = [e for e in e_nums if (c.unit or "") == (e.unit or "")]
        if not matching:
            # No unit match — skip but don't treat as contradiction.
            continue
        for e in matching:
            if e.value == 0 and c.value == 0:
                return NLILabel.ENTAILMENT, 0.9
            if abs(c.value - e.value) / max(abs(c.value), abs(e.value), 1e-9) <= 0.01:
                return NLILabel.ENTAILMENT, 0.9
            return NLILabel.CONTRADICTION, 0.92
    return None


def _verify_temporal(claim: str, evidence: str) -> Optional[tuple[NLILabel, float]]:
    c_dates = _parse_dates(claim)
    e_dates = _parse_dates(evidence)
    if not c_dates:
        return None
    if not e_dates:
        return NLILabel.NEUTRAL, 0.3

    c_years = {d.year for d in c_dates}
    e_years = {d.year for d in e_dates}
    if c_years & e_years:
        return NLILabel.ENTAILMENT, 0.8
    # Different years on a temporal claim is a contradiction.
    return NLILabel.CONTRADICTION, 0.75


def _verify_conditional(claim: str, evidence: str) -> Optional[tuple[NLILabel, float]]:
    claim_split = _split_conditional(claim)
    if not claim_split:
        return None
    c_premise, c_conclusion = claim_split
    e_split = _split_conditional(evidence) or (evidence, evidence)
    e_premise, e_conclusion = e_split

    # Scope must match: premise overlap and conclusion overlap independently.
    if not (_token_set(c_premise) & _token_set(e_premise)):
        return NLILabel.NEUTRAL, 0.4
    conclusion_overlap = _token_set(c_conclusion) & _token_set(e_conclusion)
    # If premises overlap but conclusions directly contradict, flag contradiction.
    negation_in_evidence = bool(re.search(r"\bnot\b|\bno\b|\bnever\b|\bexcluded\b|\bforbidden\b", evidence, re.IGNORECASE))
    negation_in_claim = bool(re.search(r"\bnot\b|\bno\b|\bnever\b|\bexcluded\b|\bforbidden\b", claim, re.IGNORECASE))
    if conclusion_overlap and (negation_in_evidence != negation_in_claim):
        return NLILabel.CONTRADICTION, 0.85
    if conclusion_overlap:
        return NLILabel.ENTAILMENT, 0.75
    return NLILabel.NEUTRAL, 0.4


def _verify_entity(claim: str, evidence: str) -> Optional[tuple[NLILabel, float]]:
    # Canonicalize by lowercasing and stripping common suffixes.
    def _canon(t: str) -> set[str]:
        raw = set(re.findall(r"[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3}", t))
        return {re.sub(r"\s+(Inc|Corp|Ltd|LLC|SA|GmbH)\.?$", "", e).lower() for e in raw}

    c_entities = _canon(claim)
    e_entities = _canon(evidence)
    if not c_entities:
        return None
    overlap = c_entities & e_entities
    if overlap:
        return NLILabel.ENTAILMENT, 0.7
    return NLILabel.NEUTRAL, 0.3


# ---------------------------------------------------------------------------
# Baseline NLI (lexical overlap + negation)
# ---------------------------------------------------------------------------

_NEGATION_RE = re.compile(r"\b(not|no|never|cannot|can't|won't|without)\b", flags=re.IGNORECASE)


def _baseline_nli(claim: str, evidence: str) -> tuple[NLILabel, float]:
    c_tokens = _token_set(claim)
    e_tokens = _token_set(evidence)
    if not c_tokens or not e_tokens:
        return NLILabel.NEUTRAL, 0.2
    overlap = len(c_tokens & e_tokens) / len(c_tokens)

    c_neg = bool(_NEGATION_RE.search(claim))
    e_neg = bool(_NEGATION_RE.search(evidence))

    if overlap < 0.2:
        return NLILabel.NEUTRAL, 0.3
    if overlap >= 0.4 and c_neg != e_neg:
        return NLILabel.CONTRADICTION, min(0.75, 0.3 + overlap)
    if overlap >= 0.35:
        return NLILabel.ENTAILMENT, min(0.8, 0.3 + overlap)
    return NLILabel.NEUTRAL, 0.4


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@dataclass
class VerifierDecision:
    label: NLILabel
    confidence: float
    verifier: str  # which verifier produced the label


def verify_claim_against_evidence(
    atom: AtomicClaim,
    evidence_text: str,
) -> VerifierDecision:
    """
    Apply specialized verifiers first, fall through to NLI backend, then
    baseline lexical NLI.

    Specialized verifiers only return a decision when they can handle the
    atom type and find actionable signal. Otherwise the baseline runs.
    """
    specialized_by_type = {
        AtomType.NUMERIC: _verify_numeric,
        AtomType.TEMPORAL: _verify_temporal,
        AtomType.CONDITIONAL: _verify_conditional,
        AtomType.ENTITY: _verify_entity,
    }
    specialized = specialized_by_type.get(atom.type)
    if specialized:
        result = specialized(atom.text, evidence_text)
        if result is not None:
            label, conf = result
            return VerifierDecision(label=label, confidence=conf, verifier=f"specialized:{atom.type.value}")

    if _current_backend is not None:
        label, conf = _current_backend(atom.text, evidence_text)
        return VerifierDecision(label=label, confidence=conf, verifier="nli:plugged")

    label, conf = _baseline_nli(atom.text, evidence_text)
    return VerifierDecision(label=label, confidence=conf, verifier="nli:lexical-baseline")


def annotate_evidence(
    atom: AtomicClaim,
    snippets: list[EvidenceSnippet],
    low_confidence_threshold: float = 0.5,
) -> list[EvidenceSnippet]:
    """
    Run the verifier for each snippet and attach the NLI label + confidence.
    Mutates in place for convenience but also returns the list.
    """
    for snip in snippets:
        decision = verify_claim_against_evidence(atom, snip.snippet or snip.title)
        snip.nli_label = decision.label
        snip.nli_confidence = round(decision.confidence, 4)
        if decision.confidence < low_confidence_threshold:
            snip.metadata.setdefault("warnings", []).append("low_confidence_nli")
    return snippets


__all__ = [
    "VerifierDecision",
    "set_nli_backend",
    "verify_claim_against_evidence",
    "annotate_evidence",
]
