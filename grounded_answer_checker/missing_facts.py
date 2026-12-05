"""Conservative deterministic detection of reference facts omitted by an answer."""

import re

from .evidence_matcher import compare_claim_to_evidence, content_terms, split_reference
from .models import Claim, EvaluationConfig, OmittedFact


# Predicate vocabulary keeps headings, fragments, and general prose from being
# treated as facts solely because their words do not appear in the answer.
_FACT_PREDICATES = {
    "allow", "allows", "allowed", "apply", "applies", "applied", "based", "built",
    "contain", "contains", "contained", "cost", "costs", "costed", "cover", "covers",
    "covered", "employ", "employs", "employed", "entitled", "found", "founded", "has",
    "have", "had", "include", "includes", "included", "located", "manufacture",
    "manufactures", "manufactured", "offer", "offers", "offered", "operate", "operates",
    "operated", "open", "opens", "opened", "provide", "provides", "provided", "receive",
    "receives", "received", "require", "requires", "required", "return", "returns",
    "returned", "sell", "sells", "sold", "serve", "serves", "served", "support",
    "supports", "supported", "last", "lasts", "lasted",
}
_CLAUSE_SPLIT = re.compile(r"\s*(?:;|\band\b|\bbut\b)\s+", re.IGNORECASE)
_PREDICATE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(word) for word in sorted(_FACT_PREDICATES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_TRAILING_AUXILIARIES = re.compile(r"\b(?:is|are|was|were|has|have|had|does|do|did)$", re.IGNORECASE)


def _is_meaningful_fact(text: str) -> bool:
    terms = content_terms(text)
    words = set(re.findall(r"\b[\w]+\b", text.casefold()))
    return len(terms) >= 2 and bool(words & _FACT_PREDICATES)


def _inherit_subject(first_clause: str, clause: str) -> str:
    """Add a clause's omitted subject when it begins directly with a predicate."""
    first_word = clause.split(maxsplit=1)[0].casefold() if clause.split() else ""
    if first_word not in _FACT_PREDICATES:
        return clause
    predicate = _PREDICATE_PATTERN.search(first_clause)
    if predicate is None:
        return clause
    subject = first_clause[:predicate.start()].strip(" ,")
    subject = _TRAILING_AUXILIARIES.sub("", subject).strip()
    return f"{subject} {clause}" if subject else clause


def _fact_candidates(reference: str) -> tuple[tuple[str, str], ...]:
    """Return (candidate fact, original sentence) pairs from factual statements."""
    facts: list[tuple[str, str]] = []
    for sentence in split_reference(reference):
        clauses = [part.strip(" ,.") for part in _CLAUSE_SPLIT.split(sentence) if part.strip(" ,.")]
        meaningful_clauses = [part for part in clauses if _is_meaningful_fact(part)]
        if len(meaningful_clauses) > 1:
            first_clause = meaningful_clauses[0]
            for index, part in enumerate(meaningful_clauses):
                fact = part if index == 0 else _inherit_subject(first_clause, part)
                facts.append((fact, sentence))
        elif _is_meaningful_fact(sentence):
            facts.append((sentence.rstrip(" .!?"), sentence))
    return tuple(facts)


def detect_omitted_facts(
    reference: str,
    claims: tuple[Claim, ...],
    config: EvaluationConfig | None = None,
) -> tuple[OmittedFact, ...]:
    """Identify factual reference clauses not covered by any answer claim.

    Empty references produce no omitted facts. Callers may still validate empty
    documents separately, as ``check_answer`` does.
    """
    if not isinstance(reference, str):
        raise TypeError("reference must be a string.")
    if not reference.strip():
        return ()
    settings = config or EvaluationConfig()
    omitted: list[OmittedFact] = []
    seen: set[tuple[str, str]] = set()

    for fact, source_sentence in _fact_candidates(reference):
        covered = False
        addressed_conflict = False
        for answer_claim in claims:
            signals = compare_claim_to_evidence(fact, answer_claim.text)
            if signals.hard_conflict:
                # The answer addresses this fact but contradicts it. Keep that
                # in claim evaluation instead of reporting it again as omitted.
                if signals.base_score >= settings.partial_threshold:
                    addressed_conflict = True
                continue
            if (
                signals.score >= settings.supported_threshold
                and not signals.missing_terms
                and not signals.condition_mismatch
            ):
                covered = True
                break

        key = (fact, source_sentence)
        if not covered and not addressed_conflict and key not in seen:
            omitted.append(OmittedFact(fact=fact, evidence=source_sentence))
            seen.add(key)

    return tuple(omitted)
