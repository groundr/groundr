"""
RNP Generate API — Truth-Augmented Content Generation.

POST /generate  — Send a content request → get polished, fact-checked output.

The user never sees the arbitration machinery. They send a prompt like
"Write an essay about the current US President" and receive a beautifully
written, factually grounded essay — with any model hallucinations silently
corrected using real-time web evidence.

Pipeline:
  1. Extract factual queries from the user's prompt
  2. Run the arbitration pipeline (invisible to user)
  3. Gather ground-truth evidence from SerpAPI
  4. Detect contradictions → build corrections list
  5. Synthesize polished content using verified facts only
  6. Return content + grounding metadata
"""

from __future__ import annotations

import time
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field

from api.auth import validate_api_key_demo
from api.database import ApiKeyRecord
from api.validate import (
    QueryRequest,
    validate_query,
    Citation,
    evidence_gatherer,
)
from src.content_synthesizer import content_synthesizer
from src.evidence_gatherer import EvidenceGatherer
from src.broker import _sanitize_text

router = APIRouter(prefix="/generate", tags=["Content Generation"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    """User sends a content request — Groundr generates truth-grounded content."""
    prompt: str = Field(description="The content request, e.g. 'Write a 500-word essay on Bitcoin'")
    format: str = Field(
        default="essay",
        description="Output format: essay, summary, bullet_points, report, or answer"
    )
    domain: str = Field(default="general", description="Domain context for expertise weighting")
    tone: str = Field(
        default="professional",
        description="Writing tone: professional, casual, or academic"
    )
    max_words: int = Field(default=500, ge=50, le=3000, description="Target word count")
    mode: str = Field(default="fast", description="Arbitration depth: fast or deep")


class CorrectionRecord(BaseModel):
    """A fact that the AI models got wrong and was corrected by evidence."""
    wrong_claim: str = Field(description="What the AI models originally claimed")
    correct_fact: str = Field(description="The verified ground truth from web sources")
    source: str = Field(description="The authoritative source that provided the correction")


class GenerateResponse(BaseModel):
    """Polished, truth-grounded content with full transparency."""
    content: str = Field(description="The generated, fact-checked content")
    format: str = Field(description="The format used (essay, summary, etc.)")
    grounding_status: str = Field(
        description="verified (facts confirmed), corrected (hallucinations fixed), or unverifiable"
    )
    corrections_made: List[CorrectionRecord] = Field(
        default_factory=list,
        description="Facts that were corrected during grounding"
    )
    confidence_score: float = Field(description="Overall grounding confidence (0.0-1.0)")
    citations: List[Citation] = Field(default_factory=list, description="Traceable web sources")
    sources_used: int = Field(description="Number of web sources consulted")
    models_consulted: int = Field(description="Number of AI models consulted")
    factual_queries: List[str] = Field(
        default_factory=list,
        description="The factual questions extracted and verified"
    )
    latency_ms: int = Field(description="Total processing time in milliseconds")


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@router.post("", response_model=GenerateResponse)
async def generate_content(
    payload: GenerateRequest,
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key_demo),
):
    """
    Generate truth-grounded content.

    Pipeline:
    1. Extract factual questions from the prompt
    2. Arbitrate each question through the RNP pipeline
    3. Collect verified evidence + detect contradictions
    4. Synthesize polished content constrained to verified facts
    """
    start = time.time()

    if not payload.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    # Validate format
    valid_formats = {"essay", "summary", "bullet_points", "report", "answer"}
    if payload.format not in valid_formats:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid format '{payload.format}'. Must be one of: {', '.join(valid_formats)}"
        )

    # --- Step 1: Extract factual queries from the prompt ---
    factual_queries = await content_synthesizer.extract_factual_queries(payload.prompt)

    # --- Step 2: Run arbitration for each factual query ---
    verified_facts: List[dict] = []
    corrections: List[CorrectionRecord] = []
    all_citations: List[Citation] = []
    total_models = 0
    total_sources = 0
    overall_confidence = 0.0
    had_contradiction = False

    for query_text in factual_queries[:3]:  # Cap at 3 queries to control latency
        # Build a QueryRequest for the arbitration pipeline
        arb_request = QueryRequest(
            query=query_text,
            domain=payload.domain,
            mode=payload.mode,
        )

        try:
            # Run the full arbitration pipeline
            arb_result = await validate_query(arb_request, api_key)

            total_models = max(total_models, arb_result.models_queried)

            # Check if arbitration detected a contradiction
            is_contradicted = (
                arb_result.risk_level.value == "CRITICAL"
                and any(
                    fm.mode == "contradicted_by_evidence"
                    for fm in arb_result.failure_modes
                )
            )

            if is_contradicted:
                had_contradiction = True
                # The models got it wrong — extract the correction from evidence
                model_claim = arb_result.consensus_claim
                if model_claim == "Answer blocked due to high risk or disagreement.":
                    # Get the original claim from model reliability data
                    model_claim = "Unknown (blocked)"

                # Find the correct fact from the external sources
                correct_fact = None
                correction_source = "web evidence"
                for src in arb_result.sources:
                    desc = src.get("description", "")
                    source_url = src.get("source", "")
                    reliability = src.get("reliability", 0)
                    if reliability >= 0.7 and desc:
                        correct_fact = desc
                        correction_source = source_url
                        break

                if correct_fact:
                    corrections.append(CorrectionRecord(
                        wrong_claim=model_claim,
                        correct_fact=correct_fact,
                        source=correction_source,
                    ))
                    # Add the corrected fact to verified facts
                    verified_facts.append({
                        "fact": correct_fact,
                        "source": correction_source,
                        "reliability": 0.95,
                    })
            else:
                # Models agreed and evidence confirmed — use the consensus
                if arb_result.answer:
                    verified_facts.append({
                        "fact": arb_result.answer,
                        "source": "multi-model consensus + web verification",
                        "reliability": arb_result.confidence_score,
                    })

            # Collect evidence as verified facts
            for src in arb_result.sources:
                desc = src.get("description", "")
                source_url = src.get("source", "")
                reliability = src.get("reliability", 0)
                if desc and reliability >= 0.5:
                    verified_facts.append({
                        "fact": desc,
                        "source": source_url,
                        "reliability": reliability,
                    })

            # Build citations
            for i, src in enumerate(arb_result.sources):
                if src.get("source") and not src.get("source", "").startswith("mock"):
                    total_sources += 1
                    _score, tier = EvidenceGatherer.classify_source(src.get("source", ""))
                    title = src.get("metadata", {}).get("title", src.get("source", "")[:60])
                    all_citations.append(Citation(
                        id=f"src_{len(all_citations) + 1}",
                        url=src.get("source", ""),
                        title=_sanitize_text(title),
                        trust_tier=tier,
                        snippet=_sanitize_text(src.get("description", "")[:200]),
                    ))

            overall_confidence = max(overall_confidence, arb_result.confidence_score)

        except Exception as e:
            print(f"Arbitration failed for query '{query_text}': {e}")
            continue
    # ==================================================================
    # POST-ARBITRATION: Source integrity pipeline
    # ==================================================================

    # --- Step 3A: Content-based citation deduplication ---
    # Mirror sites (arXiv, PMC, MDPI, InspireHEP) for the SAME paper
    # should count as ONE source, not four "independent" sources.
    def _normalize_title(t: str) -> str:
        """Normalize title for dedup: lowercase, strip punctuation/whitespace."""
        import re
        return re.sub(r'[^a-z0-9 ]', '', t.lower()).strip()

    seen_titles: dict[str, Citation] = {}
    for c in all_citations:
        norm = _normalize_title(c.title)
        if not norm or len(norm) < 5:
            # Skip empty or tiny titles — use URL dedup instead
            if c.url not in seen_titles:
                seen_titles[c.url] = c
        elif norm not in seen_titles:
            seen_titles[norm] = c
        # else: duplicate title from a different mirror site — skip it
    all_citations = list(seen_titles.values())[:5]
    total_sources = len(all_citations)  # Correct count after content-dedup

    # --- Step 3B: Deduplicate verified facts ---
    seen_facts = set()
    unique_facts = []
    for f in verified_facts:
        fact_key = f["fact"][:100].lower()
        if fact_key not in seen_facts:
            seen_facts.add(fact_key)
            unique_facts.append(f)
    verified_facts = unique_facts[:10]

    # --- Step 3B.5: Uncertainty marker filtering ---
    # Reject facts that contain self-contradictory uncertainty markers.
    # E.g., "X is a footballer, though not found in widely available sources"
    # = the model is GUESSING while admitting it has no evidence.
    _uncertainty_markers = [
        "though not found", "not widely available", "no reliable sources",
        "not well-documented", "could not be verified", "unverified",
        "not confirmed", "no public record", "limited information",
        "cannot be confirmed", "not well known", "little is known",
        "no widely available", "not widely recognized",
    ]
    clean_facts = []
    for f in verified_facts:
        fact_lower = f["fact"].lower()
        if any(marker in fact_lower for marker in _uncertainty_markers):
            print(f"Rejected uncertain fact: {f['fact'][:80]}...")
            continue
        clean_facts.append(f)
    verified_facts = clean_facts

    # --- Step 3C: Source diversity check ---
    # If all citations point to the same underlying work (1 unique source),
    # that is NOT independent verification. Cap confidence and flag it.
    unique_source_count = len(all_citations)
    is_circular = unique_source_count <= 1 and not corrections
    is_weak = unique_source_count < 2 and not corrections

    # --- Step 3D: Determine grounding status with hard thresholds ---
    if corrections:
        grounding_status = "corrected"
        overall_confidence = max(overall_confidence, 0.85)
    elif is_circular:
        grounding_status = "insufficient"
        overall_confidence = 0.0
    elif is_weak:
        grounding_status = "insufficient"
        overall_confidence = min(overall_confidence, 0.15)
    elif verified_facts:
        grounding_status = "verified"
        if unique_source_count == 2:
            overall_confidence = min(overall_confidence, 0.65)
        elif unique_source_count >= 3:
            overall_confidence = min(overall_confidence, 0.95)
    else:
        grounding_status = "insufficient"
        overall_confidence = 0.0

    # --- Step 3E: Entity alignment check (runs BEFORE negative finding) ---
    # Catches entity SUBSTITUTION and CLUSTERING hallucinations.
    # Runs for ALL non-insufficient statuses.
    entity_check = {"aligned": True, "mismatches": []}
    if grounding_status != "insufficient" and verified_facts:
        entity_check = await content_synthesizer.check_entity_alignment(
            original_query=payload.prompt,
            facts=verified_facts,
            citations=[{"url": c.url, "title": c.title, "snippet": c.snippet} for c in all_citations],
        )

        match_level = entity_check.get("match_level", "EXACT")
        if match_level != "EXACT":
            entities_queried = entity_check.get("entities_queried", [])
            entities_found = entity_check.get("entities_found", [])

            grounding_status = "insufficient"
            overall_confidence = 0.0
            corrections.clear()  # Purge corrections — they're based on wrong entity

            queried_str = ", ".join(entities_queried) if entities_queried else payload.prompt

            # Build logically consistent response:
            # Verdict first, then optional similar-entities section
            content = (
                f"No verified information found for \"{queried_str}\".\n\n"
                f"Groundr consulted {total_models} AI models and searched real-time "
                f"web sources but found no authoritative records matching this "
                f"specific entity.\n\n"
                f"This could mean:\n"
                f"  - The entity does not have public records.\n"
                f"  - The name may be misspelled.\n"
                f"  - This may be a private individual not indexed by web sources."
            )

            # Only show possible matches if they exist AND are clearly labeled
            if entities_found:
                found_str = "\n".join(f"  - {e}" for e in entities_found)
                content += (
                    f"\n\n"
                    f"Note: The search returned results for different entities "
                    f"with partially similar names. These are NOT confirmed matches "
                    f"and may be entirely unrelated:\n{found_str}\n\n"
                    f"Groundr does not substitute similar-sounding entities for "
                    f"the one you asked about."
                )

            latency = int((time.time() - start) * 1000)
            return GenerateResponse(
                content=content,
                format="answer",
                grounding_status=grounding_status,
                corrections_made=[],
                confidence_score=0.0,
                citations=[],  # Don't show citations for wrong entity
                sources_used=0,
                models_consulted=total_models,
                factual_queries=factual_queries[:3],
                latency_ms=latency,
            )

    # --- Step 3F: Negative finding detection ---
    # If the arbitration answer says "does not exist" / "cannot be found",
    # the core finding is a NEGATION. Status = "refuted", not "verified".
    _negation_phrases = [
        "does not exist", "doesn't exist", "could not be found",
        "cannot be found", "no such", "not found in", "no evidence",
        "no record", "no verified", "likely does not exist",
        "no paper", "no study", "not a real",
    ]
    is_negative_finding = False
    for f in verified_facts:
        fact_lower = f["fact"].lower()
        if any(phrase in fact_lower for phrase in _negation_phrases):
            is_negative_finding = True
            break

    if is_negative_finding and grounding_status == "verified":
        grounding_status = "refuted"
        overall_confidence = min(overall_confidence, 0.90)

    # --- Step 4: Synthesize, refuse, or deliver short negative finding ---
    if grounding_status == "insufficient":
        # HARD REJECTION: Don't generate content. Explain why.
        reasons = []
        if unique_source_count == 0:
            reasons.append("No verifiable web sources were found for this topic.")
        elif is_circular:
            reasons.append(
                f"Only {unique_source_count} unique source was found. "
                f"Multiple results pointed to the same underlying work, "
                f"which does not constitute independent verification."
            )
        if not verified_facts:
            reasons.append("No directly relevant facts could be extracted from available sources.")
        else:
            reasons.append(
                "The facts found were tangentially related to your query "
                "but did not directly answer it."
            )

        reason_text = " ".join(reasons)

        content = (
            f"Groundr cannot generate this content.\n\n"
            f"Reason: {reason_text}\n\n"
            f"What we checked:\n"
            f"  - {total_models} AI models were consulted for cross-referencing.\n"
            f"  - Real-time web evidence was searched via authoritative APIs.\n"
            f"  - {unique_source_count} unique independent source(s) were found after deduplication.\n\n"
            f"Why we're refusing instead of guessing:\n"
            f"A confident-sounding but unverified answer is more dangerous than an honest refusal. "
            f"Rather than stitching together tangentially related sources into a false narrative, "
            f"Groundr chooses transparency.\n\n"
            f"Suggestions:\n"
            f"  - Verify the specific claim, paper title, or entity name exists.\n"
            f"  - Try rephrasing with more specific or widely-known terms.\n"
            f"  - Consult domain-specific databases (e.g., Google Scholar, PubMed) directly."
        )
        overall_confidence = 0.0

    elif grounding_status == "refuted":
        # NEGATIVE FINDING: The thing asked about doesn't exist.
        # Generate a SHORT, SHARP answer. No padding with adjacent knowledge.
        content = await content_synthesizer.synthesize(
            original_prompt=payload.prompt,
            format_type="answer",  # Force short format regardless of user request
            tone=payload.tone,
            max_words=80,  # Hard cap — no padding
            verified_facts=verified_facts,
            corrections=[c.model_dump() for c in corrections],
            citations=[{"url": c.url, "title": c.title, "snippet": c.snippet} for c in all_citations],
            arbitration_confidence=overall_confidence,
        )

    else:
        # Evidence is strong enough — full synthesis
        content = await content_synthesizer.synthesize(
            original_prompt=payload.prompt,
            format_type=payload.format,
            tone=payload.tone,
            max_words=payload.max_words,
            verified_facts=verified_facts,
            corrections=[c.model_dump() for c in corrections],
            citations=[{"url": c.url, "title": c.title, "snippet": c.snippet} for c in all_citations],
            arbitration_confidence=overall_confidence,
        )

        # Final safety net: detect if synthesizer also flagged insufficient
        if "unable to find sufficient verified information" in content.lower():
            grounding_status = "insufficient"
            overall_confidence = 0.0

    latency = int((time.time() - start) * 1000)

    return GenerateResponse(
        content=content,
        format=payload.format if grounding_status != "refuted" else "answer",
        grounding_status=grounding_status,
        corrections_made=corrections,
        confidence_score=round(overall_confidence, 4),
        citations=all_citations,
        sources_used=unique_source_count,
        models_consulted=total_models,
        factual_queries=factual_queries[:3],
        latency_ms=latency,
    )

