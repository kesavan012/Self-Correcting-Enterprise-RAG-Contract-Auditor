from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    text: str
    source: str
    source_id: str
    chunk_index: int


def chunk_markdown(
    text: str,
    source: str,
    source_id: str,
    target_chars: int = 1400,
    overlap_chars: int = 180,
) -> list[TextChunk]:
    """Split Markdown on block boundaries while keeping tables intact where possible."""
    if target_chars <= 0 or overlap_chars < 0 or overlap_chars >= target_chars:
        raise ValueError("Require target_chars > overlap_chars >= 0.")

    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    chunks: list[str] = []
    current = ""

    for block in blocks:
        pieces = [block]
        if len(block) > target_chars:
            pieces = []
            for line in block.splitlines():
                remainder = line
                while len(remainder) > target_chars:
                    split_at = remainder.rfind(" ", 0, target_chars + 1)
                    if split_at <= 0:
                        split_at = target_chars
                    pieces.append(remainder[:split_at].strip())
                    remainder = remainder[split_at:].strip()
                if remainder:
                    pieces.append(remainder)

        for piece in pieces:
            candidate = f"{current}\n\n{piece}".strip() if current else piece
            if len(candidate) <= target_chars:
                current = candidate
                continue
            if current:
                chunks.append(current)
                available_overlap = max(0, target_chars - len(piece) - 2)
                overlap = (
                    current[-min(overlap_chars, available_overlap) :]
                    if overlap_chars and available_overlap
                    else ""
                )
                current = f"{overlap}\n\n{piece}".strip() if overlap else piece
            else:
                current = piece

    if current:
        chunks.append(current)

    return [
        TextChunk(
            chunk_id=f"{source_id}-{index}",
            text=chunk,
            source=source,
            source_id=source_id,
            chunk_index=index,
        )
        for index, chunk in enumerate(chunks)
    ]


def reciprocal_rank_fusion(
    rankings: Iterable[Iterable[str]], rank_constant: int = 60
) -> list[tuple[str, float]]:
    """Combine ordered result lists without assuming their score scales match."""
    if rank_constant <= 0:
        raise ValueError("rank_constant must be positive.")
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, item_id in enumerate(ranking, start=1):
            if item_id in seen:
                continue
            seen.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (
                rank_constant + rank
            )
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def parse_grader_result(raw: str) -> tuple[bool, str]:
    """Parse the grader's JSON result, rejecting malformed or ambiguous output."""
    import json

    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match is None:
        raise ValueError("The evidence grader did not return a JSON object.")
    payload = json.loads(match.group(0))
    sufficient = payload.get("sufficient")
    reason = payload.get("reason")
    if not isinstance(sufficient, bool) or not isinstance(reason, str):
        raise ValueError("The evidence grader returned an invalid result.")
    return sufficient, reason.strip()
