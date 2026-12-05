"""Deterministic, evidence-oriented answer checking."""

from .models import (
    Claim,
    ClaimEvaluation,
    EvaluationConfig,
    EvaluationResult,
    Evidence,
    OmittedFact,
    Verdict,
)
from .checker import check_answer
from .claim_extractor import extract_claims

__all__ = [
    "Claim",
    "ClaimEvaluation",
    "EvaluationConfig",
    "EvaluationResult",
    "Evidence",
    "OmittedFact",
    "Verdict",
    "check_answer",
    "extract_claims",
]
