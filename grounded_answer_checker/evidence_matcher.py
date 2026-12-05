"""Transparent lexical and structural signals for claim/reference matching.

These heuristics identify candidate evidence and obvious mismatches. They do
not establish semantic equivalence or factual truth.
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .models import Evidence, EvaluationConfig


_TOKEN_RE = re.compile(r"[\w]+(?:[.,]\w+)*", re.UNICODE)
_NUMBER_RE = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?%?(?!\w)")
_CONDITION_MARKERS = {
    "if", "unless", "only", "when", "whenever", "provided", "subject", "conditional",
    "before", "after", "during", "except", "required", "requires", "must", "may",
}
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for", "from",
    "has", "have", "in", "into", "is", "it", "of", "on", "or", "that", "the", "their",
    "there", "these", "this", "those", "to", "was", "were", "with", "but", "also",
}


@dataclass(frozen=True)
class MatchSignals:
    score: float
    base_score: float
    shared_terms: frozenset[str]
    missing_terms: frozenset[str]
    number_mismatch: bool
    negation_mismatch: bool
    condition_mismatch: bool
    condition_conflict: bool

    @property
    def hard_conflict(self) -> bool:
        return self.number_mismatch or self.negation_mismatch or self.condition_conflict


def split_reference(reference: str) -> tuple[str, ...]:
    """Split reference text into candidate evidence sentences."""
    if not isinstance(reference, str):
        raise TypeError("reference must be a string.")
    return tuple(
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", reference)
        if part.strip()
    )


def _tokens(text: str) -> list[str]:
    # "not only ... but also" is additive, not a negated proposition.
    normalized = re.sub(r"\bnot\s+only\b", "", text, flags=re.IGNORECASE)
    return [token.casefold() for token in _TOKEN_RE.findall(normalized)]


def content_terms(text: str) -> frozenset[str]:
    """Return normalized informative terms, excluding common function words and numbers."""
    return frozenset(
        token
        for token in _tokens(text)
        if token not in _STOPWORDS and not _NUMBER_RE.fullmatch(token)
    )


def _negations(text: str) -> set[str]:
    return {
        match.group(0).casefold()
        for match in re.finditer(
            r"\b(?:not|no|never|neither|cannot|without|"
            r"can['\u2019]t|couldn['\u2019]t|didn['\u2019]t|doesn['\u2019]t|"
            r"don['\u2019]t|hadn['\u2019]t|hasn['\u2019]t|haven['\u2019]t|"
            r"isn['\u2019]t|mustn['\u2019]t|shouldn['\u2019]t|wasn['\u2019]t|"
            r"weren['\u2019]t|won['\u2019]t|wouldn['\u2019]t)\b",
            text,
            flags=re.IGNORECASE,
        )
        if not (
            match.group(0).casefold() == "not"
            and re.match(r"\s+only\b", text[match.end():], flags=re.IGNORECASE)
        )
    }


def compare_claim_to_evidence(claim: str, evidence: str) -> MatchSignals:
    """Score one candidate pair and expose mismatch flags for policy decisions."""
    claim_tokens = _tokens(claim)
    evidence_tokens = _tokens(evidence)
    c_set, e_set = set(claim_tokens), set(evidence_tokens)
    c_content = set(content_terms(claim))
    e_content = set(content_terms(evidence))
    shared = c_content & e_content
    missing = c_content - e_content

    # Blend directional claim coverage with Jaccard similarity; neither is
    # sufficient alone, and structural mismatches below can lower the score.
    coverage = len(shared) / max(1, len(c_content))
    union = c_content | e_content
    jaccard = len(shared) / max(1, len(union))
    normalized_claim = " ".join(claim_tokens)
    normalized_evidence = " ".join(evidence_tokens)
    sequence_similarity = SequenceMatcher(None, normalized_claim, normalized_evidence).ratio()
    base_score = (0.62 * coverage) + (0.23 * jaccard) + (0.15 * sequence_similarity)
    score = base_score

    claim_numbers = set(_NUMBER_RE.findall(claim))
    evidence_numbers = set(_NUMBER_RE.findall(evidence))
    unmatched_claim_numbers = claim_numbers - evidence_numbers
    unmatched_evidence_numbers = evidence_numbers - claim_numbers
    # If both sides contain unmatched values, at least one asserted value
    # conflicts with a value in the evidence. If only the claim has an extra
    # value, treat it as an unverified additional detail instead.
    number_mismatch = bool(unmatched_claim_numbers and unmatched_evidence_numbers)
    missing_claim_numbers = bool(unmatched_claim_numbers) and not number_mismatch
    negation_mismatch = bool(_negations(claim) != _negations(evidence))
    claim_conditions = c_set & _CONDITION_MARKERS
    evidence_conditions = e_set & _CONDITION_MARKERS
    condition_mismatch = bool(claim_conditions != evidence_conditions)
    condition_conflict = any(
        left in claim_conditions and right in evidence_conditions
        for left, right in (("if", "unless"), ("unless", "if"), ("before", "after"), ("after", "before"))
    )

    if number_mismatch:
        score *= 0.25
    elif missing_claim_numbers:
        # A shared number plus an additional unverified value signals a
        # potentially compound or only partly evidenced claim.
        score *= 0.65
    if negation_mismatch:
        score *= 0.20
    if condition_conflict:
        score *= 0.20
    elif condition_mismatch:
        score *= 0.65
    return MatchSignals(
        score=max(0.0, min(1.0, score)),
        base_score=max(0.0, min(1.0, base_score)),
        shared_terms=frozenset(shared),
        missing_terms=frozenset(missing),
        number_mismatch=number_mismatch,
        negation_mismatch=negation_mismatch,
        condition_mismatch=condition_mismatch,
        condition_conflict=condition_conflict,
    )


def find_evidence(claim: str, reference: str, config: EvaluationConfig) -> tuple[tuple[Evidence, ...], MatchSignals | None]:
    """Return the strongest candidate excerpts and the best comparison signals."""
    candidates = split_reference(reference)
    ranked: list[tuple[float, str, MatchSignals]] = []
    for candidate in candidates:
        signals = compare_claim_to_evidence(claim, candidate)
        if signals.score >= config.evidence_threshold or signals.shared_terms or signals.hard_conflict:
            ranked.append((signals.score, candidate, signals))
    # Rank by the similarity before conflict penalties so a direct contradiction
    # is not hidden by a weaker sentence that merely shares generic wording.
    ranked.sort(key=lambda row: row[2].base_score, reverse=True)
    evidence_items = tuple(
        Evidence(
            excerpt=sentence,
            support_score=score,
            relation="conflicting" if signals.hard_conflict else "candidate",
        )
        for score, sentence, signals in ranked[: config.max_evidence_items]
    )
    return evidence_items, (ranked[0][2] if ranked else None)
