from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG answer/context records with Ragas."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input JSONL file")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")

    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    required = {"question", "answer", "contexts", "ground_truth"}
    if not rows or any(not required.issubset(row) for row in rows):
        parser.error(
            "Every non-empty JSONL row must include question, answer, contexts, "
            "and ground_truth."
        )

    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    dataset = Dataset.from_list(rows)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
    )
    print(result)


if __name__ == "__main__":
    main()
