import unittest
from pathlib import Path

from core import chunk_markdown, parse_grader_result, reciprocal_rank_fusion


class SampleContractTests(unittest.TestCase):
    def test_sample_contains_facts_for_expected_questions(self) -> None:
        sample_path = Path(__file__).parent / "sample_documents" / "sample_service_agreement.md"
        text = sample_path.read_text(encoding="utf-8")
        chunks = chunk_markdown(text, "sample_service_agreement.pdf", "sample")
        indexed_text = "\n".join(chunk.text for chunk in chunks)

        for expected_fact in ("45 days", "$4,800", "48 hours", "Washington"):
            with self.subTest(expected_fact=expected_fact):
                self.assertIn(expected_fact, indexed_text)


class ChunkingTests(unittest.TestCase):
    def test_chunks_preserve_source_and_split_long_documents(self) -> None:
        chunks = chunk_markdown(
            "# Terms\n\n" + ("A contract provision. " * 20),
            source="agreement.pdf",
            source_id="abc",
            target_chars=100,
            overlap_chars=10,
        )

        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].source, "agreement.pdf")
        self.assertEqual(chunks[0].chunk_id, "abc-0")
        self.assertTrue(all(chunk.text.strip() for chunk in chunks))

    def test_invalid_chunk_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            chunk_markdown("text", "file.pdf", "id", target_chars=10, overlap_chars=10)

    def test_long_lines_and_overlap_do_not_exceed_target(self) -> None:
        chunks = chunk_markdown(
            "A" * 250 + "\n\nA second paragraph.",
            source="agreement.pdf",
            source_id="abc",
            target_chars=80,
            overlap_chars=20,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.text) <= 80 for chunk in chunks))


class RetrievalUtilityTests(unittest.TestCase):
    def test_rrf_prefers_items_consistently_ranked_across_retrievers(self) -> None:
        results = reciprocal_rank_fusion(
            [["shared", "dense-only"], ["shared", "keyword-only"]]
        )

        self.assertEqual(results[0][0], "shared")

    def test_grader_rejects_malformed_or_non_boolean_results(self) -> None:
        self.assertEqual(
            parse_grader_result('{"sufficient": false, "reason": "No clause"}'),
            (False, "No clause"),
        )
        with self.assertRaises(ValueError):
            parse_grader_result('{"sufficient": "yes", "reason": "unclear"}')


if __name__ == "__main__":
    unittest.main()
