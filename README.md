# Self-Correcting Enterprise RAG & Contract Auditor

A Streamlit application for question-answering over contract and financial PDFs. It uses Docling for layout-aware PDF-to-Markdown conversion, Chroma for persistent dense vectors, BM25 for keyword retrieval, reciprocal-rank fusion, and an optional BGE cross-encoder reranker. Before drafting an answer, a language-model grader checks whether the retrieved excerpts directly support it. The system retries once with a rewritten query and refuses when evidence remains insufficient.

## Run locally

1. Use Python 3.10 or newer.
2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Start the app:

   ```powershell
   python -m streamlit run app.py
   ```

4. Enter an OpenAI-compatible API key in the sidebar, optionally set a compatible base URL, upload PDF files, and index them.

The first run downloads Docling and sentence-transformer model assets. The default BGE cross-encoder is downloaded when reranking is enabled for the first query. Chroma data is stored in `.chroma` (or `CHROMA_PATH`). Copy `.env.example` to `.env` to configure environment variables; the app loads them at startup.

The configured chat provider receives the question and retrieved excerpts for grading and answer generation. Use an organization-approved or self-hosted endpoint for confidential contracts.

## Try the included sample

Upload [`sample_documents/sample_service_agreement.pdf`](./sample_documents/sample_service_agreement.pdf), click **Parse and index PDFs**, then ask:

- “How much notice is required to end the agreement?” Expected: 45 days' written notice (after the initial term).
- “What is the Standard tier monthly fee?” Expected: $4,800.
- “How soon must Provider report a confirmed security incident?” Expected: within 48 hours after confirmation.
- “What law governs this agreement?” Expected: Washington law.
- “What is the agreement's insurance coverage limit?” Expected: the app should say that the sample does not state it.

The sample is entirely fictional. A complete UI test requires the dependencies above, a compatible chat-model API key, and—on the first run—downloads of the parser and embedding models. The source fixture can be checked without those external services by running `python -m unittest -v`.

## Benchmark Results

The benchmark was generated from the actual PDF parse, hybrid retrieval, evidence grading, and answer pipeline in this repository. It contains the five requested questions plus three PDF clause/table questions for eight test cases.

| Metric | Result |
|---|---:|
| Faithfulness | 0.8958 |
| Answer Relevance | Not available (Gemini returned 501 for answer-relevance jobs) |
| Context Precision | 0.8750 |
| Out-of-Scope Refusal Accuracy | 100.0% |
| Average End-to-End Query Latency | 9913.8 ms |
| Judge model | `gemini-3.5-flash-lite` |
| Embedding model | `gemini-embedding-001` |
| Retrieval reranking | Disabled for the benchmark run |

The refusal check was the insurance coverage-limit question. The 24 Ragas jobs completed only partially: the judge/embedding provider returned 501 or 503 errors for some jobs, so Answer Relevance is not reported as `nan` or as an invented score.

Install optional evaluation dependencies and reproduce the dataset/evaluation with:

```powershell
python -m pip install -r requirements-eval.txt
python generate_eval_dataset.py
python evaluate.py --input evaluation.jsonl
```

## Design and operational notes

- Each uploaded PDF is parsed to Markdown so table rows and layout structure are available to retrieval. Chunk boundaries prefer Markdown block boundaries; source names are retained for attribution.
- Hybrid retrieval fuses dense and BM25 rankings using reciprocal-rank fusion, avoiding incompatible raw score scales.
- The evidence grader receives the original question and the retrieved excerpts. If it says the excerpts are insufficient, the query is rewritten and retrieval is tried once more.
- The answer prompt requires excerpt citations and instructs the model to treat excerpt contents as untrusted data. This is a guardrail, not a proof against all model errors; verify important legal or financial conclusions against the cited source.
- Cost is an estimate based on token usage returned by the provider and the optional per-1,000-token rates in `.env.example`. Zero rates report zero until configured.
- Optional LangSmith tracing is off by default. To enable it, set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`; the trace records aggregate latency, cost, attempt, refusal, and source-count metrics, not prompts or document text.
- The index is local and persistent. For a multi-user deployment, use an authenticated service, managed PostgreSQL/pgvector, tenant-aware authorization, encryption, and retention controls rather than sharing a local Chroma directory.

## Tests

```powershell
python -m unittest -v
```
