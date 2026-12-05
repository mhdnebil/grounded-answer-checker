import json

import pytest

from grounded_answer_checker import EvaluationConfig, Verdict, check_answer, extract_claims
from grounded_answer_checker.cli import main
from grounded_answer_checker.claim_extractor import extract_claims
from grounded_answer_checker.missing_facts import detect_omitted_facts
from examples.example_cases import CASES


@pytest.mark.parametrize("name,reference,answer,expected", CASES)
def test_example_cases(name, reference, answer, expected):
    result = check_answer(reference, answer)
    assert len(result.evaluations) == 1, name
    evaluation = result.evaluations[0]
    assert evaluation.verdict is expected
    assert evaluation.explanation
    assert evaluation.evidence


def test_extracts_sentences_and_numbered_list_items():
    claims = extract_claims("First fact.\n1. Second fact!\n- Third fact")
    assert [claim.text for claim in claims] == ["First fact.", "Second fact!", "Third fact"]
    assert [claim.index for claim in claims] == [0, 1, 2]


def test_negation_conflict_is_not_supported_and_returns_evidence():
    result = check_answer("The service is available.", "The service is not available.")
    evaluation = result.evaluations[0]
    assert evaluation.verdict is Verdict.NOT_SUPPORTED
    assert "negation" in evaluation.explanation
    assert evaluation.evidence[0].excerpt == "The service is available."


def test_contracted_negation_is_detected():
    result = check_answer("The service is available.", "The service isn't available.")
    assert result.evaluations[0].verdict is Verdict.NOT_SUPPORTED


def test_not_only_idiom_is_not_treated_as_negation():
    result = check_answer(
        "The plan covers health and dental care.",
        "The plan covers not only health but also dental care.",
    )
    assert result.evaluations[0].verdict is Verdict.SUPPORTED


def test_unverified_additional_number_is_partial_when_other_details_match():
    result = check_answer(
        "The vehicle weighs 1,200 kg.",
        "The vehicle weighs 1,200 kg and travels 500 km.",
    )
    assert result.evaluations[0].verdict is Verdict.PARTIALLY_SUPPORTED


def test_conflicting_number_is_not_supported():
    result = check_answer("The limit is 10 requests.", "The limit is 12 requests.")
    assert result.evaluations[0].verdict is Verdict.NOT_SUPPORTED
    assert "numeric values differ" in result.evaluations[0].explanation


def test_changed_year_is_not_hidden_by_an_unchanged_price():
    result = check_answer(
        "The product costs ₹5,000 in 2024.",
        "The product costs ₹5,000 in 2025.",
    )
    assert result.evaluations[0].verdict is Verdict.NOT_SUPPORTED
    assert "numeric values differ" in result.evaluations[0].explanation


def test_direct_numeric_conflict_ranks_above_weaker_related_evidence():
    result = check_answer(
        "The product costs ₹5,000 in 2024. The product can be paid for in installments.",
        "The product costs ₹5,000 in 2025.",
    )
    assert result.evaluations[0].verdict is Verdict.NOT_SUPPORTED
    assert "2024" in result.evaluations[0].evidence[0].excerpt


def test_conflicting_if_and_unless_conditions_are_not_supported():
    result = check_answer(
        "Coverage applies if the vehicle is registered.",
        "Coverage applies unless the vehicle is registered.",
    )
    assert result.evaluations[0].verdict is Verdict.NOT_SUPPORTED
    assert "conflicting conditions" in result.evaluations[0].explanation


def test_changed_condition_is_only_partial():
    result = check_answer(
        "The warranty applies to registered vehicles.",
        "The warranty applies only to registered vehicles.",
    )
    assert result.evaluations[0].verdict is Verdict.PARTIALLY_SUPPORTED


def test_thresholds_are_configurable():
    strict = EvaluationConfig(supported_threshold=1.0, partial_threshold=0.99)
    result = check_answer("The device has a blue casing.", "The device has a blue casing.", strict)
    assert result.evaluations[0].verdict is Verdict.SUPPORTED


@pytest.mark.parametrize("reference,answer", [("", "answer"), ("reference", " ")])
def test_empty_input_is_rejected(reference, answer):
    with pytest.raises(ValueError):
        check_answer(reference, answer)


def test_invalid_threshold_order_is_rejected():
    with pytest.raises(ValueError, match="partial_threshold"):
        EvaluationConfig(supported_threshold=0.5, partial_threshold=0.7)


def test_cli_outputs_json(capsys):
    exit_code = main([
        "--reference", "The report was published in 2024.",
        "--answer", "The report was published in 2024.",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["evaluations"][0]["verdict"] == "SUPPORTED"
    assert payload["evaluations"][0]["evidence"]


def test_cli_escapes_unicode_for_legacy_console_encodings(capsys):
    exit_code = main([
        "--reference", "The product costs ₹5,000.",
        "--answer", "The product costs ₹8,000.",
    ])
    raw = capsys.readouterr().out
    payload = json.loads(raw)
    assert exit_code == 0
    assert "\\u20b9" in raw
    assert payload["evaluations"][0]["verdict"] == "NOT_SUPPORTED"


def test_cli_reports_missing_source(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--reference", "reference", "--answer", " "])
    assert exc.value.code == 2
    assert "non-empty --answer" in capsys.readouterr().err


def test_missing_facts_empty_when_reference_facts_are_covered():
    result = check_answer(
        "The company was founded in 2010. It operates in India.",
        "The company was founded in 2010. It operates in India.",
    )
    assert result.omitted_facts == ()
    assert [item.verdict for item in result.evaluations] == [Verdict.SUPPORTED, Verdict.SUPPORTED]


def test_missing_fact_from_compound_reference_keeps_original_evidence():
    result = check_answer(
        "The company was founded in 2010 and operates in India.",
        "The company was founded in 2010.",
    )
    assert result.evaluations[0].verdict is Verdict.SUPPORTED
    assert len(result.omitted_facts) == 1
    assert result.omitted_facts[0].fact == "The company operates in India"
    assert result.omitted_facts[0].evidence == "The company was founded in 2010 and operates in India."


def test_multiple_omitted_facts_are_reported_separately():
    result = check_answer(
        "The company was founded in 2010. It operates in India. The company has offices in Mumbai.",
        "The company was founded in 2010.",
    )
    assert [item.fact for item in result.omitted_facts] == ["It operates in India", "The company has offices in Mumbai"]
    assert all(item.evidence for item in result.omitted_facts)


def test_cli_returns_omissions_with_reference_evidence(capsys):
    exit_code = main([
        "--reference", "The company was founded in 2010 and operates in India.",
        "--answer", "The company was founded in 2010.",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["omitted_facts"] == [{
        "fact": "The company operates in India",
        "evidence": "The company was founded in 2010 and operates in India.",
    }]


def test_empty_or_irrelevant_reference_sections_produce_no_omitted_facts():
    claims = extract_claims("The answer is concise.")
    assert detect_omitted_facts("", claims) == ()
    result = check_answer("Overview\n\n---\n\nNotes: no further details.", "The answer is concise.")
    assert result.omitted_facts == ()
