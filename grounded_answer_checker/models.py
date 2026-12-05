"""Shared value types for answer extraction and evaluation."""

from dataclasses import dataclass, field
from enum import Enum


class Verdict(str, Enum):
    """The degree to which a claim is evidenced by the supplied reference."""

    SUPPORTED = "SUPPORTED"
    NOT_SUPPORTED = "NOT_SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"


@dataclass(frozen=True)
class Claim:
    """A single statement extracted from an answer."""

    text: str
    index: int

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("Claim text must be a string.")
        if not self.text.strip():
            raise ValueError("Claim text must not be empty.")
        if self.index < 0:
            raise ValueError("Claim index must be zero or greater.")


@dataclass(frozen=True)
class Evidence:
    """A reference excerpt considered when evaluating a claim."""

    excerpt: str
    support_score: float
    relation: str = "candidate"

    def __post_init__(self) -> None:
        if not isinstance(self.excerpt, str):
            raise TypeError("Evidence excerpt must be a string.")
        if not self.excerpt.strip():
            raise ValueError("Evidence excerpt must not be empty.")
        if not 0.0 <= self.support_score <= 1.0:
            raise ValueError("Evidence support_score must be between 0 and 1.")


@dataclass(frozen=True)
class ClaimEvaluation:
    """Verdict and rationale for one extracted claim."""

    claim: Claim
    verdict: Verdict
    explanation: str
    evidence: tuple[Evidence, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.explanation, str):
            raise TypeError("Evaluation explanation must be a string.")
        if not self.explanation.strip():
            raise ValueError("Every claim evaluation must include an explanation.")


@dataclass(frozen=True)
class OmittedFact:
    """A reference fact not covered by any extracted answer claim."""

    fact: str
    evidence: str

    def __post_init__(self) -> None:
        if not isinstance(self.fact, str) or not self.fact.strip():
            raise ValueError("Omitted fact text must be a non-empty string.")
        if not isinstance(self.evidence, str) or not self.evidence.strip():
            raise ValueError("Omitted fact evidence must be a non-empty string.")


@dataclass(frozen=True)
class EvaluationResult:
    """Complete result for an answer evaluated against a reference."""

    evaluations: tuple[ClaimEvaluation, ...]
    limitations: str = (
        "Results use deterministic text matching. They are evidence indicators, "
        "not proof of semantic understanding or guaranteed factual verification."
    )
    omitted_facts: tuple[OmittedFact, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class EvaluationConfig:
    """Tunable thresholds used by deterministic evidence matching."""

    supported_threshold: float = 0.78
    partial_threshold: float = 0.35
    evidence_threshold: float = 0.20
    max_evidence_items: int = 3

    def __post_init__(self) -> None:
        for name in ("supported_threshold", "partial_threshold", "evidence_threshold"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")
        if self.partial_threshold > self.supported_threshold:
            raise ValueError("partial_threshold must not exceed supported_threshold.")
        if self.max_evidence_items < 1:
            raise ValueError("max_evidence_items must be at least 1.")
