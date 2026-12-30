from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

from document_parser import parse_pdf_to_markdown
from rag_engine import CorrectiveRAG, HybridIndex, content_id, default_storage_path


ROOT = Path(__file__).resolve().parent
PDF_PATH = ROOT / "sample_documents" / "sample_service_agreement.pdf"
OUTPUT_PATH = ROOT / "evaluation.jsonl"

BENCHMARK_CASES = [
    (
        "How much notice is required to end the agreement?",
        "45 days' written notice after the initial term.",
    ),
    (
        "What is the Standard tier monthly fee?",
        "$4,800 per month.",
    ),
    (
        "How soon must Provider report a confirmed security incident?",
        "Within 48 hours after confirmation.",
    ),
    (
        "What law governs this agreement?",
        "Washington law.",
    ),
    (
        "What is the agreement's insurance coverage limit?",
        "The sample agreement does not state an insurance coverage limit.",
    ),
    (
        "What is the Growth tier monthly fee?",
        "$8,250 per month.",
    ),
    (
        "What is the per-page overage fee?",
        "$0.08 per page.",
    ),
    (
        "What is the agreement's aggregate liability cap?",
        "Fees paid or payable in the twelve months before the event giving rise to the claim.",
    ),
]


def main() -> None:
    load_dotenv(ROOT / ".env")

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Create .env with OPENAI_API_KEY=<your key>."
        )

    markdown = parse_pdf_to_markdown(PDF_PATH)
    pdf_bytes = PDF_PATH.read_bytes()
    index = HybridIndex(persist_directory=default_storage_path())
    indexed_chunks = index.add_document(
        markdown,
        source=PDF_PATH.name,
        source_id=content_id(PDF_PATH.name, pdf_bytes),
    )

    rag = CorrectiveRAG(
        index,
        api_key,
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
    )

    latencies_ms: list[float] = []
    insurance_refused = False

    with OUTPUT_PATH.open("w", encoding="utf-8") as output:
        for question, ground_truth in BENCHMARK_CASES:
            print(f"Processing: {question}", flush=True)
            result = rag.answer(question, top_k=5, use_reranker=False)
            latency_ms = result.latency_seconds * 1000
            latencies_ms.append(latency_ms)
            if question == BENCHMARK_CASES[4][0]:
                insurance_refused = (
                    result.refusal_reason is not None
                    or "not stated" in result.answer.lower()
                    or "can't answer" in result.answer.lower()
                    or "cannot answer" in result.answer.lower()
                )

            row = {
                "question": question,
                "answer": result.answer,
                "contexts": [chunk.text for chunk in result.sources],
                "ground_truth": ground_truth,
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    out_of_scope_refusal_accuracy = 100.0 * float(insurance_refused)
    average_latency_ms = sum(latencies_ms) / len(latencies_ms)

    print(
        f"Indexed {indexed_chunks} chunks from {PDF_PATH.name}; "
        f"wrote {len(BENCHMARK_CASES)} rows to {OUTPUT_PATH.name}"
    )
    print(
        f"Out-of-Scope Refusal Accuracy: "
        f"{out_of_scope_refusal_accuracy:.1f}%"
    )
    print(f"Average End-to-End Query Latency: {average_latency_ms:.1f} ms")


if __name__ == "__main__":
    main()
