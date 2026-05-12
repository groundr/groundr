"""
RNP Core — Agent and NegotiationEngine implementations.

This module contains the runtime logic:
- Agent: submits assertions drawn from its own belief system, tracks reputation.
- NegotiationEngine: detects conflicts using semantic similarity, resolves
  them using configurable strategies (Bayesian update, weighted consensus,
  majority vote, highest confidence), supports multi-agent group negotiation,
  and maintains agent reputation scores.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from typing import Optional, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

from .schemas import (
    Assertion,
    AssertionStatus,
    Conflict,
    ConflictType,
    Evidence,
    EvidenceType,
    NegotiationResult,
    NegotiationStrategy,
    SharedReality,
)

logger = logging.getLogger("rnp")


# ---------------------------------------------------------------------------
# Numeric Reasoning Helpers
# ---------------------------------------------------------------------------

# Multipliers for word-based numbers ("million", "billion", etc.)
_MAGNITUDE_MAP = {
    "hundred": 1e2,
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
    "trillion": 1e12,
}


def extract_numbers(text: str) -> List[float]:
    """
    Extract all numeric values from a text string.
    
    Handles:
    - Plain integers: "8258035" or "8,258,035"
    - Decimals with magnitude words: "8.3 million", "2.9 billion"
    - Plain decimals: "8.8"
    
    Returns a list of raw float values, largest first.
    """
    results: List[float] = []
    lower = text.lower()

    # Pattern 1: number + magnitude word (e.g. "8.3 million", "2.9 billion")
    mag_pattern = re.compile(
        r'(\d+(?:[.,]\d+)?)\s*(hundred|thousand|million|billion|trillion)',
        re.IGNORECASE,
    )
    for match in mag_pattern.finditer(lower):
        num_str = match.group(1).replace(",", "")
        magnitude = _MAGNITUDE_MAP.get(match.group(2).lower(), 1)
        try:
            results.append(float(num_str) * magnitude)
        except ValueError:
            pass

    # Pattern 2: comma-separated integers (e.g. "8,258,035")
    comma_pattern = re.compile(r'\b(\d{1,3}(?:,\d{3})+)\b')
    for match in comma_pattern.finditer(text):
        num_str = match.group(1).replace(",", "")
        val = float(num_str)
        if val not in results:
            results.append(val)

    # Pattern 3: plain large numbers without commas (e.g. "8258035")
    # Only grab numbers > 1000 to avoid matching years, percentages, etc.
    plain_pattern = re.compile(r'\b(\d{5,})\b')
    for match in plain_pattern.finditer(text):
        # Make sure this wasn't already captured by comma_pattern
        val = float(match.group(1))
        if val not in results:
            results.append(val)

    # Sort largest first (most likely to be the "main" number)
    results.sort(reverse=True)
    return results


def numeric_agreement(nums_a: List[float], nums_b: List[float]) -> str:
    """
    Compare two lists of extracted numbers and determine agreement level.
    
    Returns:
        "AGREEMENT"  — numbers within 15% of each other
        "RANGE"      — numbers within 25% (acceptable variation)
        "CONFLICT"   — numbers differ by more than 25%
        "UNKNOWN"    — no comparable numbers found
    """
    if not nums_a or not nums_b:
        return "UNKNOWN"

    # Compare the largest number from each claim (the "main" statistic)
    a, b = nums_a[0], nums_b[0]
    
    # Guard against zero division
    if max(a, b) == 0:
        return "AGREEMENT" if a == b else "CONFLICT"

    diff = abs(a - b) / max(a, b)

    if diff < 0.15:
        return "AGREEMENT"
    elif diff < 0.25:
        return "RANGE"
    else:
        return "CONFLICT"


# ---------------------------------------------------------------------------
# Attribution Reasoning Helpers
# ---------------------------------------------------------------------------

# Keywords that signal a multi-contributor answer
_ATTRIBUTION_KEYWORDS = [
    "multiple", "various", "many", "contributions", "contributors",
    "not a single", "no single", "several", "collaborative", "credited",
    "often credited", "considered", "regarded", "known as", "father of",
    "developed by", "team", "researchers", "engineers", "scientists",
    "along with", "together with", "as well as", "and others",
    "key figures", "notable figures", "pioneered",
]


def detect_multi_attribution(claim_a: str, claim_b: str) -> bool:
    """
    Detect if two claims describe the same multi-contributor event
    from different perspectives (e.g., "who invented the computer").
    
    Returns True if the claims appear to be attribution variations
    rather than genuine disagreements.
    """
    lower_a = claim_a.lower()
    lower_b = claim_b.lower()
    
    # Check 1: Do either or both claims use multi-attribution language?
    attr_score = 0
    for keyword in _ATTRIBUTION_KEYWORDS:
        if keyword in lower_a:
            attr_score += 1
        if keyword in lower_b:
            attr_score += 1
    
    # Check 2: Extract named entities (proper nouns) from both claims
    entities_a = set(re.findall(r'\b[A-Z][a-z]{2,}\b', claim_a))
    entities_b = set(re.findall(r'\b[A-Z][a-z]{2,}\b', claim_b))
    
    # Remove common non-entity words that get capitalized at sentence start
    non_entities = {'The', 'This', 'That', 'These', 'There', 'They', 'What',
                    'Who', 'How', 'While', 'However', 'Although', 'Some',
                    'Many', 'Several', 'Various', 'Multiple', 'Key', 'Other'}
    entities_a -= non_entities
    entities_b -= non_entities
    
    shared_entities = entities_a & entities_b
    all_entities = entities_a | entities_b
    
    # If models share at least 1 named entity AND have 3+ total entities,
    # this is likely a multi-contributor topic
    many_entities = len(all_entities) >= 3
    has_shared = len(shared_entities) >= 1
    
    # Decision: multi-attribution if we see attribution language + shared entities
    if attr_score >= 2 and has_shared and many_entities:
        return True
    
    # Strong signal: both claims mention 3+ named entities (even without keywords)
    if has_shared and len(entities_a) >= 2 and len(entities_b) >= 2:
        return True
    
    return False


# ---------------------------------------------------------------------------
# Intent & Action Reasoning (Semantic Harmonizer)
# ---------------------------------------------------------------------------

# Positive/Safe markers
_SAFE_MARKERS = {"safe", "recommended", "allowed", "okay", "benefit", "useful", "yes"}
# Negative/Cautionary markers
_CAUTION_MARKERS = {"caution", "risk", "danger", "unsafe", "not recommended", "avoid", "careful", "supervision", "warning", "no", "don't", "not safe", "consult"}
# Actionable/Conditional markers
_CONDITION_MARKERS = {"doctor", "physician", "medical", "professional", "if", "when", "unless", "only under"}

def extract_intent(text: str) -> dict:
    """
    Extract high-level intent, risk polarity, and conditions from text.
    Focuses on 'Actionable Consensus' rather than surface wording.
    """
    lower = text.lower()
    
    # 1. Determine Polarity (Safe vs Caution)
    caution_score = sum(1 for m in _CAUTION_MARKERS if m in lower)
    safe_score = sum(1 for m in _SAFE_MARKERS if m in lower)
    
    polarity = "neutral"
    if caution_score > safe_score:
        polarity = "cautionary"
    elif safe_score > caution_score:
        polarity = "positive"
        
    # 2. Extract specific actions/conditions
    has_doctor = any(m in lower for m in {"doctor", "physician", "medical supervision", "professional"})
    is_prohibited = any(m in lower for m in {"avoid", "not recommended", "don't", "not safe", "unsafe"})
    
    return {
        "polarity": polarity,
        "has_doctor_condition": has_doctor,
        "is_prohibited": is_prohibited,
        "caution_level": caution_score
    }

def intents_align(intent_a: dict, intent_b: dict) -> bool:
    """
    Check if two intents are semantically aligned even if wording differs.
    """
    # If both are cautionary and both mention consulting a doctor, they align.
    if intent_a["polarity"] == intent_b["polarity"] == "cautionary":
        if intent_a["has_doctor_condition"] == intent_b["has_doctor_condition"]:
            return True
        # Even if only one mentions doctor, if both are cautionary/prohibitive, they align in risk
        if intent_a["is_prohibited"] == intent_b["is_prohibited"]:
            return True
            
    # If both are positive
    if intent_a["polarity"] == intent_b["polarity"] == "positive":
        return True
        
    return False


# ---------------------------------------------------------------------------
# Semantic Similarity Helpers
# ---------------------------------------------------------------------------


def compute_semantic_similarity(text_a: str, text_b: str) -> float:
    """
    Compute semantic similarity between two text strings.
    
    Uses multiple approaches:
    1. Exact match check
    2. Word set overlap (handles word order differences)
    3. TF-IDF with n-grams (captures context)
    
    Returns a value between 0.0 (completely different) and 1.0 (identical).
    """
    if not text_a.strip() or not text_b.strip():
        return 1.0 if text_a.strip() == text_b.strip() else 0.0

    # Exact match (case-insensitive)
    if text_a.strip().lower() == text_b.strip().lower():
        return 1.0

    try:
        # Normalize text: lowercase, remove punctuation, split into words
        import re
        words_a = set(re.findall(r'\b\w+\b', text_a.lower()))
        words_b = set(re.findall(r'\b\w+\b', text_b.lower()))
        
        # Word overlap ratio (Jaccard similarity)
        if not words_a or not words_b:
            word_overlap = 0.0
        else:
            intersection = words_a.intersection(words_b)
            union = words_a.union(words_b)
            word_overlap = len(intersection) / len(union) if union else 0.0
        
        # TF-IDF similarity for context
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            lowercase=True,
            strip_accents="unicode"
        )
        tfidf_matrix = vectorizer.fit_transform([text_a, text_b])
        tfidf_similarity = float(sklearn_cosine(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
        
        # Combine both similarities with weights
        # Word overlap gets more weight for short sentences, TF-IDF for longer ones
        avg_length = (len(words_a) + len(words_b)) / 2
        word_weight = min(0.7, 0.3 + (0.4 / max(avg_length, 1)))
        tfidf_weight = 1.0 - word_weight
        
        combined_similarity = (word_overlap * word_weight) + (tfidf_similarity * tfidf_weight)
        
        # Entity-based similarity boost
        entities_a = set(re.findall(r'\b[A-Z][a-z]{2,}\b', text_a))
        entities_b = set(re.findall(r'\b[A-Z][a-z]{2,}\b', text_b))
        if entities_a and entities_b:
            shared_entities = entities_a.intersection(entities_b)
            entity_score = len(shared_entities) / max(len(entities_a | entities_b), 1)
            if entity_score > 0.5:
                combined_similarity = max(combined_similarity, 0.7)
            if len(shared_entities) >= 2:
                combined_similarity = max(combined_similarity, 0.8)

        # Boost similarity for sentences with same core meaning but different structure
        # Check if they contain the same key content words (excluding common stop words)
        stop_words = {'the', 'is', 'are', 'was', 'were', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        content_a = words_a - stop_words
        content_b = words_b - stop_words
        
        if content_a and content_b:
            content_overlap = len(content_a.intersection(content_b)) / len(content_a.union(content_b))
            # If content words are very similar, boost the overall similarity
            if content_overlap > 0.6: # Reduced from 0.8
                combined_similarity = max(combined_similarity, 0.75)
            if content_overlap > 0.8:
                combined_similarity = max(combined_similarity, 0.9)
        
        return float(combined_similarity)
        
    except ValueError:
        # Fallback for edge cases (e.g. only stop words)
        return 1.0 if text_a.strip().lower() == text_b.strip().lower() else 0.0


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent:
    """
    An AI agent that holds beliefs and can submit assertions
    to the negotiation engine. Tracks reputation over time.
    """

    def __init__(
        self,
        agent_id: str,
        name: str,
        expertise: Optional[dict[str, float]] = None,
        reputation: float = 0.5,
    ):
        """
        Args:
            agent_id: Unique identifier for this agent.
            name: Human-readable name.
            expertise: Mapping of domain -> expertise weight (0–1).
                       Used by the negotiation engine to weight assertions.
            reputation: Overall trust score (0–1), adjusted after negotiations.
        """
        self.agent_id = agent_id
        self.name = name
        self.expertise: dict[str, float] = expertise or {}
        self.reputation: float = max(0.0, min(1.0, reputation))
        self.assertions: list[Assertion] = []
        self._history: list[Assertion] = []
        self._wins: int = 0
        self._losses: int = 0

    def domain_weight(self, domain: str) -> float:
        """Return the agent's expertise weight for *domain* (default 0.5)."""
        return self.expertise.get(domain, 0.5)

    def effective_domain_weight(self, domain: str) -> float:
        """Domain expertise weighted by agent reputation."""
        return self.domain_weight(domain) * (0.5 + 0.5 * self.reputation)

    def make_assertion(
        self,
        domain: str,
        claim: str,
        confidence: float,
        evidence: Optional[list[Evidence]] = None,
        tags: Optional[list[str]] = None,
        valid_until=None,
    ) -> Assertion:
        """Create an assertion and register it locally."""
        assertion = Assertion(
            agent_id=self.agent_id,
            domain=domain,
            claim=claim,
            confidence=confidence,
            evidence=evidence or [],
            tags=tags or [],
            valid_until=valid_until,
        )
        self.assertions.append(assertion)
        self._history.append(assertion)
        logger.info("[%s] Asserted: %s (conf=%.2f)", self.name, claim, confidence)
        return assertion

    def retract(self, assertion_id: str) -> bool:
        """Mark an assertion as superseded and remove from active list."""
        for i, a in enumerate(self.assertions):
            if a.id == assertion_id:
                a.status = AssertionStatus.SUPERSEDED
                self.assertions.pop(i)
                return True
        return False

    def record_win(self) -> None:
        """Record a negotiation win and boost reputation."""
        self._wins += 1
        self.reputation = min(1.0, self.reputation + 0.02)

    def record_loss(self) -> None:
        """Record a negotiation loss and reduce reputation."""
        self._losses += 1
        self.reputation = max(0.0, self.reputation - 0.01)

    @property
    def win_rate(self) -> float:
        """Win rate across all negotiations."""
        total = self._wins + self._losses
        return self._wins / total if total > 0 else 0.0

    def __repr__(self) -> str:
        return (
            f"Agent(id={self.agent_id!r}, name={self.name!r}, "
            f"assertions={len(self.assertions)}, reputation={self.reputation:.2f})"
        )


# ---------------------------------------------------------------------------
# Negotiation Engine
# ---------------------------------------------------------------------------

class NegotiationEngine:
    """
    Core engine that:
    1. Collects assertions from multiple agents.
    2. Detects conflicts using semantic similarity within the same domain.
    3. Resolves conflicts using a chosen strategy (including majority vote).
    4. Supports multi-agent group negotiation.
    5. Adjusts agent reputation after each resolution.
    6. Produces a SharedReality snapshot.
    """

    # Similarity below this threshold → conflict (different enough to disagree)
    CONFLICT_SIMILARITY_THRESHOLD = 0.75

    def __init__(
        self,
        default_strategy: NegotiationStrategy = NegotiationStrategy.BAYESIAN_UPDATE,
        similarity_threshold: float = 0.75,
    ):
        self.default_strategy = default_strategy
        self.CONFLICT_SIMILARITY_THRESHOLD = similarity_threshold
        self.agents: dict[str, Agent] = {}
        self.all_assertions: list[Assertion] = []
        self.conflicts: list[Conflict] = []
        self.results: list[NegotiationResult] = []

    # --- Registration ---------------------------------------------------

    def register_agent(self, agent: Agent) -> None:
        """Register an agent with the engine."""
        self.agents[agent.agent_id] = agent
        logger.info("Registered agent: %s", agent.name)

    def submit_assertion(self, assertion: Assertion) -> None:
        """Accept an assertion into the engine's pool."""
        self.all_assertions.append(assertion)
        logger.info(
            "Received assertion [%s] from agent %s: %s",
            assertion.id[:8],
            assertion.agent_id,
            assertion.claim,
        )

    def submit_all(self) -> None:
        """Pull in every active assertion from every registered agent."""
        for agent in self.agents.values():
            for assertion in agent.assertions:
                if assertion.id not in {a.id for a in self.all_assertions}:
                    self.submit_assertion(assertion)

    # --- Conflict Detection (Semantic) ------------------------------------

    def detect_conflicts(self) -> list[Conflict]:
        """
        Compare assertions within the same domain using semantic similarity.

        A conflict is registered when two agents make semantically different
        claims about the same domain (cosine similarity below threshold).
        Expired assertions are auto-rejected and skipped.
        """
        self.conflicts.clear()
        by_domain: dict[str, list[Assertion]] = defaultdict(list)
        for a in self.all_assertions:
            # Auto-reject expired assertions
            if a.is_expired:
                if a.status not in (AssertionStatus.REJECTED, AssertionStatus.SUPERSEDED):
                    a.status = AssertionStatus.REJECTED
                    logger.info("Auto-rejected expired assertion [%s]", a.id[:8])
                continue
            if a.status not in (AssertionStatus.REJECTED, AssertionStatus.SUPERSEDED):
                by_domain[a.domain].append(a)

        for domain, assertions in by_domain.items():
            seen_pairs: set[tuple[str, str]] = set()
            for i, a in enumerate(assertions):
                for b in assertions[i + 1:]:
                    if a.agent_id == b.agent_id:
                        continue
                    pair = tuple(sorted([a.id, b.id]))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    # -------------------------------------------------
                    # STEP 1: Numeric reasoning (runs BEFORE text comparison)
                    # -------------------------------------------------
                    nums_a = extract_numbers(a.claim)
                    nums_b = extract_numbers(b.claim)
                    num_agree = numeric_agreement(nums_a, nums_b)

                    # Semantic similarity check
                    similarity = compute_semantic_similarity(a.claim, b.claim)

                    # If numbers agree, this is NOT a conflict regardless of text similarity
                    if num_agree in ("AGREEMENT", "RANGE"):
                        conflict_type = ConflictType.NUMERIC_VARIATION
                        # Record it as a "conflict" so the harmonizer can merge the claims,
                        # but the type ensures risk stays LOW.
                        conflict = Conflict(
                            assertion_a_id=a.id,
                            assertion_b_id=b.id,
                            domain=domain,
                            conflict_type=conflict_type,
                            similarity_score=round(similarity, 4),
                            description=(
                                f"Agent {a.agent_id} claims '{a.claim}' vs "
                                f"Agent {b.agent_id} claims '{b.claim}' "
                                f"(numeric agreement: {num_agree}, text similarity: {similarity:.2%})"
                            ),
                        )
                        self.conflicts.append(conflict)
                        logger.info(
                            "Numeric variation in [%s]: %s — %s",
                            domain, num_agree, conflict.description,
                        )
                        continue  # Skip to next pair — this is resolved

                    # -------------------------------------------------
                    # STEP 2: Attribution reasoning (multi-contributor topics)
                    # -------------------------------------------------
                    if detect_multi_attribution(a.claim, b.claim):
                        conflict_type = ConflictType.MULTI_ATTRIBUTION
                        conflict = Conflict(
                            assertion_a_id=a.id,
                            assertion_b_id=b.id,
                            domain=domain,
                            conflict_type=conflict_type,
                            similarity_score=round(similarity, 4),
                            description=(
                                f"Agent {a.agent_id} claims '{a.claim}' vs "
                                f"Agent {b.agent_id} claims '{b.claim}' "
                                f"(multi-attribution: same topic, different emphasis)"
                            ),
                        )
                        self.conflicts.append(conflict)
                        logger.info(
                            "Multi-attribution variation in [%s]: %s",
                            domain, conflict.description,
                        )
                        continue  # Skip to next pair — this is resolved

                    # -----------------------------------------------------------------
                    # STEP 3: Intent & Action reasoning (Aligned Caution)
                    # -----------------------------------------------------------------
                    intent_a = extract_intent(a.claim)
                    intent_b = extract_intent(b.claim)

                    if intents_align(intent_a, intent_b):
                        conflict_type = ConflictType.CONTEXTUAL_VARIATION
                        # Boost similarity score since they agree on action/intent
                        similarity = max(similarity, 0.85)
                        conflict = Conflict(
                            assertion_a_id=a.id,
                            assertion_b_id=b.id,
                            domain=domain,
                            conflict_type=conflict_type,
                            similarity_score=round(similarity, 4),
                            description=(
                                f"Intent-level agreement (aligned {intent_a['polarity']}). "
                                f"Variation in wording detected, but core advice matches."
                            ),
                        )
                        self.conflicts.append(conflict)
                        logger.info("Aligned intent in [%s]: %s", domain, conflict.description)
                        continue

                    # -------------------------------------------------
                    # STEP 4: Fallback to Semantic similarity
                    # -------------------------------------------------
                    if similarity < self.CONFLICT_SIMILARITY_THRESHOLD:
                        # Determine conflict type based on similarity AND content analysis
                        if similarity < 0.3:
                            # Check for contextual variation even at low similarity
                            stop_words = {'the', 'is', 'are', 'was', 'were', 'a', 'an', 'and', 'or',
                                          'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
                                          'its', 'it', 'as', 'has', 'have', 'been', 'this', 'that',
                                          'about', 'around', 'approximately', 'estimated', 'current',
                                          'people', 'population'}
                            words_a = set(re.findall(r'\b\w+\b', a.claim.lower())) - stop_words
                            words_b = set(re.findall(r'\b\w+\b', b.claim.lower())) - stop_words
                            
                            entities_a = set(re.findall(r'\b[A-Z][a-z]+\b', a.claim))
                            entities_b = set(re.findall(r'\b[A-Z][a-z]+\b', b.claim))
                            shared_entities = entities_a & entities_b
                            
                            content_overlap = (len(words_a & words_b) / len(words_a | words_b)
                                               if (words_a | words_b) else 0)
                            
                            if shared_entities and content_overlap > 0.25:
                                conflict_type = ConflictType.CONTEXTUAL_VARIATION
                            else:
                                conflict_type = ConflictType.DIRECT
                        elif similarity < 0.85:
                            # Check if this is a contextual variation (same entity, different scope)
                            stop_words = {'the', 'is', 'are', 'was', 'were', 'a', 'an', 'and', 'or',
                                          'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
                                          'its', 'it', 'as', 'has', 'have', 'been', 'this', 'that',
                                          'about', 'around', 'approximately', 'estimated', 'current',
                                          'people', 'population'}
                            words_a = set(re.findall(r'\b\w+\b', a.claim.lower())) - stop_words
                            words_b = set(re.findall(r'\b\w+\b', b.claim.lower())) - stop_words
                            
                            entities_a = set(re.findall(r'\b[A-Z][a-z]+\b', a.claim))
                            entities_b = set(re.findall(r'\b[A-Z][a-z]+\b', b.claim))
                            shared_entities = entities_a & entities_b
                            
                            content_overlap = (len(words_a & words_b) / len(words_a | words_b)
                                               if (words_a | words_b) else 0)
                            
                            if shared_entities and content_overlap > 0.25:
                                conflict_type = ConflictType.CONTEXTUAL_VARIATION
                            elif similarity < 0.55:
                                conflict_type = ConflictType.PARTIAL
                            else:
                                conflict_type = ConflictType.TEMPORAL
                        else:
                            conflict_type = ConflictType.TEMPORAL

                        conflict = Conflict(
                            assertion_a_id=a.id,
                            assertion_b_id=b.id,
                            domain=domain,
                            conflict_type=conflict_type,
                            similarity_score=round(similarity, 4),
                            description=(
                                f"Agent {a.agent_id} claims '{a.claim}' vs "
                                f"Agent {b.agent_id} claims '{b.claim}' "
                                f"(similarity: {similarity:.2%})"
                            ),
                        )
                        self.conflicts.append(conflict)
                        logger.info(
                            "Conflict detected in [%s]: similarity=%.2f — %s",
                            domain, similarity, conflict.description,
                        )

        return self.conflicts


    # --- Resolution Strategies -------------------------------------------

    def _resolve_bayesian(self, a: Assertion, b: Assertion) -> NegotiationResult:
        """
        Bayesian-inspired update: treat each assertion's effective score
        as a likelihood and compute a posterior-like ratio.
        Uses reputation-weighted domain expertise.
        """
        conflict_id = ""  # will be set by caller
        score_a = a.effective_score
        score_b = b.effective_score

        # Apply reputation-weighted agent expertise
        agent_a = self.agents.get(a.agent_id)
        agent_b = self.agents.get(b.agent_id)
        weight_a = agent_a.effective_domain_weight(a.domain) if agent_a else 0.5
        weight_b = agent_b.effective_domain_weight(b.domain) if agent_b else 0.5

        weighted_a = score_a * weight_a
        weighted_b = score_b * weight_b

        total = weighted_a + weighted_b
        if total == 0:
            return NegotiationResult(
                conflict_id=conflict_id,
                winning_assertion_id=None,
                merged_claim=f"Insufficient evidence: '{a.claim}' vs '{b.claim}'",
                strategy_used=NegotiationStrategy.BAYESIAN_UPDATE,
                resulting_confidence=0.0,
                rationale="Both agents scored 0; no basis for resolution.",
            )

        posterior_a = weighted_a / total
        posterior_b = weighted_b / total

        if abs(posterior_a - posterior_b) < 0.05:
            return NegotiationResult(
                conflict_id=conflict_id,
                winning_assertion_id=None,
                merged_claim=f"Uncertain between: '{a.claim}' and '{b.claim}'",
                strategy_used=NegotiationStrategy.BAYESIAN_UPDATE,
                resulting_confidence=round(max(posterior_a, posterior_b), 4),
                rationale=(
                    f"Posterior scores nearly equal (A={posterior_a:.4f}, B={posterior_b:.4f}). "
                    "Neither agent has a decisive advantage."
                ),
            )

        winner = a if posterior_a > posterior_b else b
        loser = b if winner is a else a
        winner_posterior = max(posterior_a, posterior_b)

        return NegotiationResult(
            conflict_id=conflict_id,
            winning_assertion_id=winner.id,
            merged_claim=winner.claim,
            strategy_used=NegotiationStrategy.BAYESIAN_UPDATE,
            resulting_confidence=round(winner_posterior, 4),
            rationale=(
                f"Agent {winner.agent_id}'s claim selected. "
                f"Posterior: {winner_posterior:.4f} vs {min(posterior_a, posterior_b):.4f}. "
                f"Evidence weight (A={a.evidence_weight:.2f}, B={b.evidence_weight:.2f}), "
                f"Domain expertise (A={weight_a:.2f}, B={weight_b:.2f})."
            ),
        )

    def _resolve_weighted_consensus(self, a: Assertion, b: Assertion) -> NegotiationResult:
        """Pick the assertion with the higher effective_score × domain_weight."""
        agent_a = self.agents.get(a.agent_id)
        agent_b = self.agents.get(b.agent_id)
        wa = a.effective_score * (agent_a.effective_domain_weight(a.domain) if agent_a else 0.5)
        wb = b.effective_score * (agent_b.effective_domain_weight(b.domain) if agent_b else 0.5)

        winner = a if wa >= wb else b
        return NegotiationResult(
            conflict_id="",
            winning_assertion_id=winner.id,
            merged_claim=winner.claim,
            strategy_used=NegotiationStrategy.WEIGHTED_CONSENSUS,
            resulting_confidence=round(max(wa, wb), 4),
            rationale=f"Weighted scores: A={wa:.4f}, B={wb:.4f}.",
        )

    def _resolve_highest_confidence(self, a: Assertion, b: Assertion) -> NegotiationResult:
        """Simply pick whichever assertion has the higher (decayed) confidence."""
        conf_a = a.decayed_confidence()
        conf_b = b.decayed_confidence()
        winner = a if conf_a >= conf_b else b
        return NegotiationResult(
            conflict_id="",
            winning_assertion_id=winner.id,
            merged_claim=winner.claim,
            strategy_used=NegotiationStrategy.HIGHEST_CONFIDENCE,
            resulting_confidence=max(conf_a, conf_b),
            rationale=f"Decayed confidence: A={conf_a:.4f}, B={conf_b:.4f}.",
        )

    # Threshold: average evidence_weight below this → potential hallucination
    HALLUCINATION_EVIDENCE_THRESHOLD = 0.3

    def _cluster_evidence_score(self, cluster: list[Assertion]) -> float:
        """Average evidence_weight across all assertions in a cluster."""
        if not cluster:
            return 0.0
        return sum(a.evidence_weight for a in cluster) / len(cluster)

    def _resolve_majority_vote(self, domain: str, assertions: list[Assertion]) -> list[NegotiationResult]:
        """
        Evidence-aware majority vote.

        1. Group assertions by semantic similarity.
        2. For each cluster compute:
           - vote_score   = Σ agent effective_domain_weight
           - evidence_avg = mean evidence_weight of members
           - truth_score  = 0.5 * vote_score + 0.5 * evidence_avg × cluster_size
        3. The cluster with the highest truth_score wins.
        4. If the winning cluster's evidence_avg < HALLUCINATION_EVIDENCE_THRESHOLD,
           the result is flagged as a potential consensus hallucination.
        """
        if len(assertions) < 2:
            return []

        # --- Cluster assertions by semantic similarity ---
        clusters: list[list[Assertion]] = []
        for a in assertions:
            placed = False
            for cluster in clusters:
                sim = compute_semantic_similarity(a.claim, cluster[0].claim)
                if sim >= self.CONFLICT_SIMILARITY_THRESHOLD:
                    cluster.append(a)
                    placed = True
                    break
            if not placed:
                clusters.append([a])

        if len(clusters) <= 1:
            return []  # No conflict — all claims are similar enough

        # --- Compute blended truth score for each cluster ---
        # Each entry: (truth_score, vote_score, evidence_avg, cluster)
        scored_clusters: list[tuple[float, float, float, list[Assertion]]] = []
        for cluster in clusters:
            total_vote = 0.0
            for a in cluster:
                agent = self.agents.get(a.agent_id)
                vote = (agent.effective_domain_weight(a.domain) if agent else 0.5)
                total_vote += vote

            evidence_avg = self._cluster_evidence_score(cluster)
            # Blend: 50% agent vote weight + 50% evidence contribution
            truth_score = 0.5 * total_vote + 0.5 * evidence_avg * len(cluster)
            scored_clusters.append((truth_score, total_vote, evidence_avg, cluster))

        # Sort by truth_score (highest first)
        scored_clusters.sort(key=lambda x: x[0], reverse=True)
        winning_truth_score, winning_vote, winning_evidence_avg, winning_cluster = scored_clusters[0]
        winning_assertion = max(winning_cluster, key=lambda a: a.effective_score)

        # --- Hallucination detection ---
        hallucination_warning = ""
        if winning_evidence_avg < self.HALLUCINATION_EVIDENCE_THRESHOLD:
            hallucination_warning = (
                " ⚠ POTENTIAL CONSENSUS HALLUCINATION: The winning cluster's "
                f"average evidence weight is only {winning_evidence_avg:.2f} "
                f"(below threshold {self.HALLUCINATION_EVIDENCE_THRESHOLD}). "
                "High model agreement with low evidence reliability suggests "
                "hallucination snowballing."
            )
            logger.warning(
                "Potential consensus hallucination in [%s]: evidence_avg=%.2f",
                domain, winning_evidence_avg,
            )

        total_truth = sum(ts for ts, _, _, _ in scored_clusters)
        results: list[NegotiationResult] = []
        # Mark winners and losers
        for truth_score, vote_score, evidence_avg, cluster in scored_clusters[1:]:
            for a in cluster:
                result = NegotiationResult(
                    conflict_id="",
                    winning_assertion_id=winning_assertion.id,
                    merged_claim=winning_assertion.claim,
                    strategy_used=NegotiationStrategy.MAJORITY_VOTE,
                    resulting_confidence=round(
                        winning_truth_score / total_truth if total_truth > 0 else 0.0, 4
                    ),
                    rationale=(
                        f"Evidence-aware majority vote: winning cluster has "
                        f"{len(winning_cluster)} supporter(s) with truth_score "
                        f"{winning_truth_score:.4f} (vote={winning_vote:.4f}, "
                        f"evidence_avg={winning_evidence_avg:.4f}). "
                        f"Losing claim '{a.claim}' had truth_score {truth_score:.4f}."
                        f"{hallucination_warning}"
                    ),
                )
                results.append(result)

        return results

    # --- Main Resolution Pipeline ----------------------------------------

    def resolve_conflict(
        self,
        conflict: Conflict,
        strategy: Optional[NegotiationStrategy] = None,
    ) -> NegotiationResult:
        """Resolve a single conflict using the specified strategy."""
        strat = strategy or self.default_strategy

        a = next((x for x in self.all_assertions if x.id == conflict.assertion_a_id), None)
        b = next((x for x in self.all_assertions if x.id == conflict.assertion_b_id), None)
        if a is None or b is None:
            raise ValueError(f"Assertion(s) referenced by conflict {conflict.id} not found.")

        if strat == NegotiationStrategy.BAYESIAN_UPDATE:
            result = self._resolve_bayesian(a, b)
        elif strat == NegotiationStrategy.WEIGHTED_CONSENSUS:
            result = self._resolve_weighted_consensus(a, b)
        elif strat == NegotiationStrategy.HIGHEST_CONFIDENCE:
            result = self._resolve_highest_confidence(a, b)
        else:
            result = self._resolve_bayesian(a, b)  # fallback

        result.conflict_id = conflict.id

        # Update assertion statuses and agent reputation
        if result.winning_assertion_id:
            loser_id = (
                conflict.assertion_b_id
                if result.winning_assertion_id == conflict.assertion_a_id
                else conflict.assertion_a_id
            )
            for assertion in self.all_assertions:
                if assertion.id == result.winning_assertion_id:
                    assertion.status = AssertionStatus.ACCEPTED
                    winner_agent = self.agents.get(assertion.agent_id)
                    if winner_agent:
                        winner_agent.record_win()
                elif assertion.id == loser_id:
                    assertion.status = AssertionStatus.REJECTED
                    loser_agent = self.agents.get(assertion.agent_id)
                    if loser_agent:
                        loser_agent.record_loss()

        self.results.append(result)
        return result

    def negotiate(self, strategy: Optional[NegotiationStrategy] = None) -> list[NegotiationResult]:
        """
        Full pipeline: submit all → detect conflicts → resolve all.

        If strategy is MAJORITY_VOTE, uses group negotiation per domain.
        Otherwise resolves conflicts pairwise as before.
        """
        strat = strategy or self.default_strategy
        self.submit_all()
        self.detect_conflicts()

        results: list[NegotiationResult] = []

        if strat == NegotiationStrategy.MAJORITY_VOTE:
            # Group negotiation: cluster all assertions by domain, vote per domain
            by_domain: dict[str, list[Assertion]] = defaultdict(list)
            for a in self.all_assertions:
                if a.status not in (AssertionStatus.REJECTED, AssertionStatus.SUPERSEDED):
                    by_domain[a.domain].append(a)

            for domain, assertions in by_domain.items():
                domain_results = self._resolve_majority_vote(domain, assertions)
                for result in domain_results:
                    # Find or create conflict IDs for results
                    if self.conflicts:
                        domain_conflicts = [c for c in self.conflicts if c.domain == domain]
                        if domain_conflicts:
                            result.conflict_id = domain_conflicts[0].id

                    # Update statuses and reputation
                    if result.winning_assertion_id:
                        for a in assertions:
                            if a.id == result.winning_assertion_id:
                                a.status = AssertionStatus.ACCEPTED
                                winner_agent = self.agents.get(a.agent_id)
                                if winner_agent:
                                    winner_agent.record_win()
                            elif a.status == AssertionStatus.PENDING:
                                # Check if this assertion is in a losing cluster
                                sim = compute_semantic_similarity(
                                    a.claim,
                                    next(
                                        x.claim for x in self.all_assertions
                                        if x.id == result.winning_assertion_id
                                    ),
                                )
                                if sim < self.CONFLICT_SIMILARITY_THRESHOLD:
                                    a.status = AssertionStatus.REJECTED
                                    loser_agent = self.agents.get(a.agent_id)
                                    if loser_agent:
                                        loser_agent.record_loss()

                    self.results.append(result)
                    results.append(result)
        else:
            # Standard pairwise resolution
            for conflict in self.conflicts:
                result = self.resolve_conflict(conflict, strategy)
                results.append(result)

        # Accept any uncontested assertions
        contested_ids = set()
        for c in self.conflicts:
            contested_ids.add(c.assertion_a_id)
            contested_ids.add(c.assertion_b_id)

        for a in self.all_assertions:
            if a.id not in contested_ids and a.status == AssertionStatus.PENDING:
                a.status = AssertionStatus.ACCEPTED

        return results

    # --- Shared Reality --------------------------------------------------

    def build_shared_reality(self, domain: Optional[str] = None) -> list[SharedReality]:
        """
        Build SharedReality snapshots, optionally filtered to a single domain.
        """
        by_domain: dict[str, list[Assertion]] = defaultdict(list)
        for a in self.all_assertions:
            if a.status == AssertionStatus.ACCEPTED:
                if domain is None or a.domain == domain:
                    by_domain[a.domain].append(a)

        realities: list[SharedReality] = []
        for d, assertions in by_domain.items():
            domain_results = [r for r in self.results if any(
                a.domain == d for a in self.all_assertions
                if a.id in (r.winning_assertion_id,)
            )]
            sr = SharedReality(
                domain=d,
                resolved_claims=domain_results,
                active_assertions=[a.id for a in assertions],
            )
            realities.append(sr)
        return realities
