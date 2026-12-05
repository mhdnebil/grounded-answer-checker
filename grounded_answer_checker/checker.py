"""Public orchestration API for grounded answer checking."""

from .claim_extractor import extract_claims
from .evaluator import evaluate_answer
from .missing_facts import detect_omitted_facts
from .models import EvaluationConfig, EvaluationResult


def check_answer(
    reference: str,
    answer: str,
    config: EvaluationConfig | None = None,
) -> EvaluationResult:
    """Extract answer claims and evaluate them against a reference document."""
    if not isinstance(reference, str):
        raise TypeError("reference must be a string.")
    if not reference.strip():
        raise ValueError("reference must not be empty.")
    claims = extract_claims(answer)
    result = evaluate_answer(reference, claims, config)
    # Omission detection is an independent, additive result. The claim verdicts
    # above are returned unchanged.
    return EvaluationResult(
        evaluations=result.evaluations,
        limitations=result.limitations,
        omitted_facts=detect_omitted_facts(reference, claims, config),
    )
