"""Command-line interface for the grounded answer checker."""

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .checker import check_answer
from .models import EvaluationConfig, EvaluationResult


def _text_source(parser: argparse.ArgumentParser, inline: str | None, file_path: str | None, label: str) -> str:
    if inline is not None and file_path is not None:
        parser.error(f"provide only one of --{label} or --{label}-file")
    if file_path is not None:
        try:
            value = Path(file_path).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            parser.error(f"could not read {label} file {file_path!r}: {exc}")
        if not value.strip():
            parser.error(f"{label} file must not be empty")
        return value
    if inline is None or not inline.strip():
        parser.error(f"provide non-empty --{label} or --{label}-file")
    return inline


def _result_dict(result: EvaluationResult) -> dict[str, object]:
    return {
        "evaluations": [
            {
                "claim": item.claim.text,
                "index": item.claim.index,
                "verdict": item.verdict.value,
                "explanation": item.explanation,
                "evidence": [
                    {
                        "excerpt": evidence.excerpt,
                        "score": round(evidence.support_score, 3),
                        "relation": evidence.relation,
                    }
                    for evidence in item.evidence
                ],
            }
            for item in result.evaluations
        ],
        "omitted_facts": [
            {"fact": item.fact, "evidence": item.evidence}
            for item in result.omitted_facts
        ],
        "limitations": result.limitations,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grounded-answer-checker",
        description="Check answer claims against a supplied reference using deterministic text matching.",
    )
    parser.add_argument("--reference", help="reference document text")
    parser.add_argument("--reference-file", help="UTF-8 file containing the reference document")
    parser.add_argument("--answer", help="AI-generated answer text")
    parser.add_argument("--answer-file", help="UTF-8 file containing the answer")
    parser.add_argument("--supported-threshold", type=float, default=0.78)
    parser.add_argument("--partial-threshold", type=float, default=0.35)
    parser.add_argument("--evidence-threshold", type=float, default=0.20)
    parser.add_argument("--format", choices=("json",), default="json", help="output format (default: json)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    reference = _text_source(parser, args.reference, args.reference_file, "reference")
    answer = _text_source(parser, args.answer, args.answer_file, "answer")
    try:
        config = EvaluationConfig(
            supported_threshold=args.supported_threshold,
            partial_threshold=args.partial_threshold,
            evidence_threshold=args.evidence_threshold,
        )
        result = check_answer(reference, answer, config)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    # Escaping non-ASCII keeps output safe for Windows consoles using legacy
    # encodings while remaining valid, Unicode-preserving JSON.
    json.dump(_result_dict(result), sys.stdout, ensure_ascii=True, indent=2)
    sys.stdout.write("\n")
    return 0
