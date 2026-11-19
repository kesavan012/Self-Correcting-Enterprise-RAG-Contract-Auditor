from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import APIError

from document_parser import parse_pdf_to_markdown
from rag_engine import CorrectiveRAG, HybridIndex, content_id, default_storage_path

load_dotenv()

st.set_page_config(page_title="Contract Auditor", page_icon="📑", layout="wide")
st.title("Self-Correcting Enterprise RAG")
st.caption(
    "Ask questions about contracts and financial documents. Answers are grounded "
    "in retrieved excerpts; unsupported questions are refused."
)


@st.cache_resource
def load_index(path: str) -> HybridIndex:
    return HybridIndex(persist_directory=path)


with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "OpenAI-compatible API key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Used for evidence grading, query correction, and answer generation.",
    )
    model = st.text_input(
        "Chat model", value=os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )
    base_url = st.text_input(
        "API base URL (optional)", value=os.getenv("OPENAI_BASE_URL", "")
    )
    top_k = st.slider("Evidence chunks", min_value=2, max_value=10, value=5)
    use_reranker = st.checkbox("Cross-encoder reranking", value=True)
    st.caption("First run downloads Docling and embedding/reranker model files.")

index = load_index(default_storage_path())

st.subheader("1. Add documents")
uploads = st.file_uploader(
    "Upload PDF contracts or reports",
    type=["pdf"],
    accept_multiple_files=True,
)
if st.button("Parse and index PDFs", disabled=not uploads):
    for upload in uploads or []:
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
                handle.write(upload.getvalue())
                temporary_path = handle.name
            with st.spinner(f"Parsing {upload.name} with Docling..."):
                markdown = parse_pdf_to_markdown(temporary_path)
                count = index.add_document(
                    markdown,
                    source=Path(upload.name).name,
                    source_id=content_id(upload.name, upload.getvalue()),
                )
            st.success(f"Indexed {upload.name}: {count} chunks.")
        except (OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not index {upload.name}: {error}")
        finally:
            if temporary_path:
                Path(temporary_path).unlink(missing_ok=True)

st.subheader("2. Ask with evidence")
question = st.text_area(
    "Question", placeholder="What is the termination notice period?"
)
if st.button("Ask", type="primary", disabled=not question.strip()):
    if not api_key:
        st.error("Configure an API key in the sidebar to grade and generate answers.")
    elif index.collection.count() == 0:
        st.error("Upload and index at least one PDF first.")
    else:
        try:
            rag = CorrectiveRAG(index, api_key, model=model, base_url=base_url)
            with st.spinner("Retrieving, grading, and preparing a cited answer..."):
                result = rag.answer(
                    question, top_k=top_k, use_reranker=use_reranker
                )
            st.markdown(result.answer)
            left, middle, right = st.columns(3)
            left.metric("Retrieval attempts", result.retrieval_attempts)
            middle.metric("Latency", f"{result.latency_seconds:.2f}s")
            right.metric("Estimated model cost", f"${result.estimated_cost_usd:.5f}")
            if result.refusal_reason:
                st.warning(f"Evidence check: {result.refusal_reason}")
            with st.expander("Retrieved evidence"):
                for number, chunk in enumerate(result.sources, start=1):
                    st.markdown(f"**[{number}] {chunk.source}**")
                    st.write(chunk.text)
        except (APIError, OSError, RuntimeError, ValueError) as error:
            st.error(f"RAG request failed: {error}")

with st.sidebar:
    st.divider()
    st.caption(f"Indexed chunks: {index.collection.count()}")
