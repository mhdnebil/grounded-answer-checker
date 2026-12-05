"""Claim evaluation policy, separated from text similarity signals."""

from .evidence_matcher import find_evidence
from .models import (
    Claim,
    ClaimEvaluation,
    EvaluationConfig,
    EvaluationResult,
    Evidence,
    Verdict,
)


def evaluate_claim(
    claim: Claim,
    reference: str,
    config: EvaluationConfig | None = None,
) -> ClaimEvaluation:
    """Evaluate one claim and include the strongest available reference excerpts."""
    settings = config or EvaluationConfig()
    evidence, signals = find_evidence(claim.text, reference, settings)
    if signals is None:
        return ClaimEvaluation(
            claim=claim,
            verdict=Verdict.NOT_SUPPORTED,
            explanation="No reference sentence contained a meaningful textual match for this claim.",
        )

    if signals.hard_conflict:
        conflicts: list[str] = []
        if signals.number_mismatch:
            conflicts.append("the numeric values differ")
        if signals.negation_mismatch:
            conflicts.append("the claim and evidence differ in negation")
        if signals.condition_conflict:
            conflicts.append("the claim and evidence state conflicting conditions")
        return ClaimEvaluation(
            claim=claim,
            verdict=Verdict.NOT_SUPPORTED,
            explanation=(
                "A candidate reference sentence overlaps with the claim, but "
                + " and ".join(conflicts)
                + "; the evidence does not support the claim as written."
            ),
            evidence=evidence,
        )

    if (
        signals.score >= settings.supported_threshold
        and not signals.missing_terms
        and not signals.condition_mismatch
    ):
        explanation = "The candidate reference evidence closely matches the claim's wording and details."
        verdict = Verdict.SUPPORTED
    elif signals.score >= settings.partial_threshold and signals.shared_terms:
        verdict = Verdict.PARTIALLY_SUPPORTED
        missing = ", ".join(sorted(signals.missing_terms)) or "some wording or details"
        if signals.condition_mismatch:
            explanation = (
                "The reference overlaps with part of the claim, but the condition differs; "
                "the conditional detail is not fully established."
            )
        else:
            explanation = (
                f"The reference overlaps with part of the claim, but does not establish: {missing}."
            )
    else:
        verdict = Verdict.NOT_SUPPORTED
        explanation = (
            "The available reference excerpt is too dissimilar to establish this claim."
        )

    return ClaimEvaluation(claim=claim, verdict=verdict, explanation=explanation, evidence=evidence)


def evaluate_answer(
    reference: str,
    claims: tuple[Claim, ...],
    config: EvaluationConfig | None = None,
) -> EvaluationResult:
    """Evaluate all extracted claims against one reference document."""
    if not isinstance(reference, str):
        raise TypeError("reference must be a string.")
    if not reference.strip():
        raise ValueError("reference must not be empty.")
    evaluations = tuple(evaluate_claim(claim, reference, config) for claim in claims)
    return EvaluationResult(evaluations=evaluations)
