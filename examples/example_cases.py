"""Three requested illustration cases; run with ``python -m examples.example_cases``."""

from grounded_answer_checker import Verdict, check_answer


CASES = (
    (
        "fully supported",
        "The vehicle weighs 1,200 kg.",
        "The vehicle weighs 1,200 kg.",
        Verdict.SUPPORTED,
    ),
    (
        "unsupported numerical claim",
        "The vehicle weighs 1,200 kg.",
        "The vehicle weighs 1,400 kg.",
        Verdict.NOT_SUPPORTED,
    ),
    (
        "partially supported compound claim",
        "The vehicle weighs 1,200 kg.",
        "The vehicle weighs 1,200 kg and uses a battery.",
        Verdict.PARTIALLY_SUPPORTED,
    ),
)


if __name__ == "__main__":
    for name, reference, answer, expected in CASES:
        result = check_answer(reference, answer)
        print(f"{name}: {result.evaluations[0].verdict.value} (expected {expected.value})")
        print(f"  {result.evaluations[0].explanation}")
