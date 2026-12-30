from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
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
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    judge_model = os.getenv("OPENAI_MODEL", "gemini-3.5-flash-lite")
    embedding_model = os.getenv("RAGAS_EMBEDDING_MODEL", "gemini-embedding-001")
    if not api_key:
        parser.error("OPENAI_API_KEY is required for Ragas evaluation.")

    llm = ChatOpenAI(
        model=judge_model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        timeout=60,
        max_retries=2,
    )
    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        api_key=api_key,
        base_url=base_url,
    )

    dataset = Dataset.from_list(rows)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings,
        batch_size=1,
    )
    print(result)


if __name__ == "__main__":
    main()
