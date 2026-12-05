# Grounded Answer Checker

A small Python package that extracts sentence-sized claims from an answer and compares them with a supplied reference document. It uses deterministic text signals and requires no external services or runtime dependencies.

## Quick start

Python 3.10 or later is required. From this directory, run:

```powershell
python -m grounded_answer_checker --reference-file reference.txt --answer-file answer.txt
```

You can also pass text inline:

```powershell
python -m grounded_answer_checker --reference "The plan lasts 12 months." --answer "The plan lasts 12 months."
```

The command writes JSON containing a verdict, explanation, and available reference excerpts for each extracted claim. It also returns `omitted_facts` separately, with each item including a reference fact and its original sentence as evidence. Thresholds can be adjusted with `--supported-threshold`, `--partial-threshold`, and `--evidence-threshold`.

Install for a console command with `python -m pip install -e .`, then use `grounded-answer-checker --reference-file reference.txt --answer-file answer.txt`.

## Python API

```python
from grounded_answer_checker import check_answer

result = check_answer(
    reference="The report was published in 2024.",
    answer="The report was published in 2024.",
)
for item in result.evaluations:
    print(item.claim.text, item.verdict.value, item.explanation)
```

Use `EvaluationConfig` to tune score thresholds:

```python
from grounded_answer_checker import EvaluationConfig, check_answer

config = EvaluationConfig(supported_threshold=0.82, partial_threshold=0.40)
result = check_answer(reference_text, answer_text, config)
```

## Examples and tests

The three example cases are in `examples/example_cases.py`. Run them with:

```powershell
python -m examples.example_cases
```

Run the test suite with `python -m pytest` (pytest is only needed for development).

## How to read the verdicts

- `SUPPORTED`: candidate evidence contains all detected claim content terms, clears the configured score threshold, and has no detected condition mismatch.
- `PARTIALLY_SUPPORTED`: some meaningful terms overlap, but claim details or conditions remain unmatched.
- `NOT_SUPPORTED`: no meaningful evidence was found, the match is too weak, or a numeric or negation conflict was detected.

Evidence scores are heuristic ranking signals. The checker does not understand meaning, resolve paraphrases reliably, or guarantee factual verification. Sentence splitting can also miss relationships across sentences, and number/condition rules can misread unrelated details. Review the quoted evidence before relying on a verdict.

Omission detection uses a small deterministic predicate vocabulary and splits simple coordinated clauses. It ignores headings and fragments that do not look like factual statements, but it can miss facts expressed with unfamiliar verbs or paraphrases and can flag a fact that is worded differently in the answer. It does not change per-claim verdicts, and its omissions should be reviewed as candidate gaps rather than a complete list of missing information.
