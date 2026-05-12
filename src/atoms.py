"""
Groundr Atomizer — Claim decomposition and decontextualization.

The atomizer is a first-class product component. Every verification run
records `atomizer_version` so downstream analytics can detect regressions.

v0 implementation is rule-based (deterministic, auditable, cheap) with a
pluggable LLM-based upgrade path. Rule-based atomization is intentionally
conservative: it prefers to keep content together rather than over-split.

Public surface:
- `ATOMIZER_VERSION`  — version string persisted to replay log.
- `atomize(text, query=None)` → list[AtomicClaim]
- `StabilityReport` + `measure_stability(...)` — for the golden set.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional

from .verify_schemas import AtomicClaim, AtomSensitivity, AtomType

ATOMIZER_VERSION = "rule-0.1.0"

# Sentence splitter conservative enough for common AI answers.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

# Conjunctions that safely mark a boundary between independent sub-claims.
_CONJUNCTION_RE = re.compile(
    r",?\s+(?:and|but|however|whereas|while)\s+(?=[A-Z0-9])",
    flags=re.IGNORECASE,
)

# Rough SROM parser (best effort — we do NOT require correct grammar).
_SROM_RE = re.compile(
    r"^(?P<subject>[A-Z][\w\s\-'\.]{1,80}?)\s+"
    r"(?P<relation>is|are|was|were|has|have|had|introduced|launched|requires|costs|equals|became|includes|excludes|contains)\s+"
    r"(?P<object>.+?)"
    r"(?:\s+(?P<modifier>in\s+\d{4}|since\s+\d{4}|for\s+\w+|per\s+\w+))?$",
    flags=re.IGNORECASE,
)

_NUMERIC_MARKERS_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:%|percent|usd|eur|gbp|kg|g|m|km|mph|bps|°c|°f)?\b"
    r"|\b\d{1,3}(?:,\d{3})+\b",
    flags=re.IGNORECASE,
)

_TEMPORAL_MARKERS_RE = re.compile(
    r"\b(?:on\s+)?\d{1,2}\s+\w+\s+\d{4}"
    r"|\b\w+\s+\d{1,2},\s+\d{4}"
    r"|\b(?:in|since|during|before|after|by)\s+\d{4}\b"
    r"|\b\d{4}\s*-\s*\d{4}\b"
    r"|\b\d{4}\b",
    flags=re.IGNORECASE,
)

_CONDITIONAL_MARKERS_RE = re.compile(
    r"\b(?:if|when|unless|provided that|assuming|in case)\b",
    flags=re.IGNORECASE,
)

_ENTITY_MARKERS_RE = re.compile(
    r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b"  # simple proper noun sequence
)

_PRONOUN_RE = re.compile(
    r"\b(it|its|he|his|him|she|her|they|them|their|this|that|these|those)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def _classify_atom(text: str) -> AtomType:
    # Temporal is a narrower subset of "contains a number", so check it first.
    if _TEMPORAL_MARKERS_RE.search(text):
        return AtomType.TEMPORAL
    if _CONDITIONAL_MARKERS_RE.search(text):
        return AtomType.CONDITIONAL
    if _NUMERIC_MARKERS_RE.search(text):
        return AtomType.NUMERIC
    # Entity detection: 2+ proper-noun chunks and no verb-like tokens.
    if len(_ENTITY_MARKERS_RE.findall(text)) >= 2 and not re.search(r"\b(is|are|was|were|has|have)\b", text):
        return AtomType.ENTITY
    if re.search(r"\b(step|first|next|then|finally|must|should)\b", text, flags=re.IGNORECASE):
        return AtomType.PROCEDURAL
    return AtomType.FACT


def _classify_sensitivity(text: str, atom_type: AtomType) -> AtomSensitivity:
    """Light heuristic — production can upgrade via domain classifier."""
    lowered = text.lower()
    if any(k in lowered for k in ("dose", "medication", "dosage", "refund", "legal", "compliance", "regulation")):
        return AtomSensitivity.CRITICAL
    if atom_type in (AtomType.NUMERIC, AtomType.TEMPORAL, AtomType.CONDITIONAL):
        return AtomSensitivity.HIGH
    if atom_type == AtomType.ENTITY:
        return AtomSensitivity.MEDIUM
    return AtomSensitivity.MEDIUM


def _parse_srom(text: str) -> dict[str, Optional[str]]:
    m = _SROM_RE.match(text.strip())
    if not m:
        return {"subject": None, "relation": None, "object": None, "modifier": None}
    return {
        "subject": (m.group("subject") or "").strip() or None,
        "relation": (m.group("relation") or "").strip() or None,
        "object": (m.group("object") or "").strip().rstrip(".") or None,
        "modifier": (m.group("modifier") or "").strip() or None,
    }


# ---------------------------------------------------------------------------
# Decontextualization
# ---------------------------------------------------------------------------

def _decontextualize(sentence: str, previous: Optional[str], query: Optional[str]) -> tuple[str, bool]:
    """
    Resolve pronouns / trailing references using the previous sentence
    or the question if it provides a clear subject.

    Returns (new_text, success).
    Success is False when pronouns remain unresolved.
    """
    text = sentence.strip()
    if not _PRONOUN_RE.search(text):
        return text, True

    antecedent = None
    if previous:
        # Pull the leading noun phrase from the previous sentence.
        lead = re.match(r"^(?:The\s+)?([A-Z][\w\s\-']{1,60}?)\b", previous.strip())
        if lead:
            antecedent = lead.group(1).strip()
    if not antecedent and query:
        lead = re.match(r"^(?:What|Who|Which|Does|Is|Are|How|When|Where)\s+(?:is|are|was|were|does|do)?\s*(?:the\s+)?([\w\s\-']{2,60})",
                         query.strip(), flags=re.IGNORECASE)
        if lead:
            antecedent = lead.group(1).strip().rstrip("?.").strip()

    if not antecedent:
        return text, False

    replaced = _PRONOUN_RE.sub(antecedent, text, count=1)
    still_pronouns = bool(_PRONOUN_RE.search(replaced))
    return replaced, not still_pronouns


# ---------------------------------------------------------------------------
# Atomization
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    sentences = _SENTENCE_SPLIT_RE.split(text)
    # Also split on strong conjunctions for safety.
    out: list[str] = []
    for s in sentences:
        parts = _CONJUNCTION_RE.split(s)
        out.extend(p.strip(" .") for p in parts if p.strip())
    return [s for s in out if s]


def _stable_atom_id(text: str) -> str:
    h = hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()[:10]
    return f"a_{h}"


def atomize(
    text: str,
    query: Optional[str] = None,
    source_model: Optional[str] = None,
) -> list[AtomicClaim]:
    """
    Decompose a model answer into atomic, decontextualized claims.

    Rule-based v0. Stable atom IDs (hash of text) make regression testing
    possible: identical inputs produce identical atom sets.
    """
    if not text or not text.strip():
        return []

    sentences = _split_sentences(text)
    atoms: list[AtomicClaim] = []
    previous_raw: Optional[str] = None

    for sent in sentences:
        if len(sent) < 4:
            continue
        decontextualized, ok = _decontextualize(sent, previous_raw, query)
        atom_type = _classify_atom(decontextualized)
        sensitivity = _classify_sensitivity(decontextualized, atom_type)
        srom = _parse_srom(decontextualized)
        atom = AtomicClaim(
            id=_stable_atom_id(decontextualized),
            text=decontextualized.rstrip(". ") + (" " if decontextualized.endswith(".") else ""),
            type=atom_type,
            sensitivity=sensitivity,
            source_models=[source_model] if source_model else [],
            subject=srom["subject"],
            relation=srom["relation"],
            object=srom["object"],
            modifier=srom["modifier"],
        )
        # Record if decontextualization succeeded (used by stability metrics).
        if not ok:
            atom.text = decontextualized  # keep original with pronouns
        atoms.append(atom)
        previous_raw = sent

    return _dedupe_atoms(atoms)


def _dedupe_atoms(atoms: list[AtomicClaim]) -> list[AtomicClaim]:
    seen: set[str] = set()
    out: list[AtomicClaim] = []
    for a in atoms:
        key = a.text.lower().strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(a)
    return out


def merge_atom_sources(
    grouped: list[tuple[str, list[AtomicClaim]]],
) -> list[AtomicClaim]:
    """
    Merge atoms from multiple models. Atoms with identical stable IDs get
    their `source_models` combined.
    """
    combined: dict[str, AtomicClaim] = {}
    for model, atoms in grouped:
        for a in atoms:
            existing = combined.get(a.id)
            if existing is None:
                new_atom = a.model_copy(deep=True)
                if model and model not in new_atom.source_models:
                    new_atom.source_models.append(model)
                combined[a.id] = new_atom
            else:
                if model and model not in existing.source_models:
                    existing.source_models.append(model)
    return list(combined.values())


# ---------------------------------------------------------------------------
# Stability measurement (golden-set harness)
# ---------------------------------------------------------------------------

@dataclass
class StabilityReport:
    atom_count_variance: float
    decontextualization_success_rate: float
    over_split_rate: float
    missed_atom_rate: float
    passes_threshold: bool


def measure_stability(
    input_text: str,
    gold_atoms: list[str],
    runs: int = 3,
    thresholds: Optional[dict[str, float]] = None,
) -> StabilityReport:
    """
    Run the atomizer `runs` times on the same input and compare to a gold set.

    - atom_count_variance: stddev of atom counts across runs (0 = fully stable).
    - decontextualization_success_rate: fraction of atoms that contain no
      unresolved pronouns.
    - over_split_rate: atoms not present in gold (false positives).
    - missed_atom_rate: gold atoms not produced (false negatives).
    """
    thresholds = thresholds or {
        "max_atom_count_variance": 0.0,
        "min_decontext_success": 0.8,
        "max_over_split": 0.2,
        "max_missed": 0.2,
    }

    runs_atoms: list[list[AtomicClaim]] = [atomize(input_text) for _ in range(runs)]
    counts = [len(a) for a in runs_atoms]
    mean = sum(counts) / len(counts)
    variance = sum((c - mean) ** 2 for c in counts) / len(counts)

    first = runs_atoms[0]
    decontext_ok = sum(1 for a in first if not _PRONOUN_RE.search(a.text))
    decontext_rate = decontext_ok / max(len(first), 1)

    produced_texts = {a.text.lower().strip().rstrip(".") for a in first}
    gold_texts = {g.lower().strip().rstrip(".") for g in gold_atoms}

    over_split = produced_texts - gold_texts
    missed = gold_texts - produced_texts
    over_split_rate = len(over_split) / max(len(produced_texts), 1)
    missed_rate = len(missed) / max(len(gold_texts), 1)

    passes = (
        variance <= thresholds["max_atom_count_variance"]
        and decontext_rate >= thresholds["min_decontext_success"]
        and over_split_rate <= thresholds["max_over_split"]
        and missed_rate <= thresholds["max_missed"]
    )

    return StabilityReport(
        atom_count_variance=round(variance, 4),
        decontextualization_success_rate=round(decontext_rate, 4),
        over_split_rate=round(over_split_rate, 4),
        missed_atom_rate=round(missed_rate, 4),
        passes_threshold=passes,
    )


__all__ = [
    "ATOMIZER_VERSION",
    "atomize",
    "merge_atom_sources",
    "StabilityReport",
    "measure_stability",
]
