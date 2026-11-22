import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rag_service


class Vectors(list):
    def tolist(self):
        return list(self)


class FakeEmbedder:
    def encode(self, texts):
        return Vectors([[float(len(text))] for text in texts])


class FakeCollection:
    def __init__(self):
        self.records = {}
        self.query_result = None

    def get(self, where=None, include=None):
        source = (where or {}).get("source")
        items = [
            (key, value)
            for key, value in self.records.items()
            if source is None or value["metadata"]["source"] == source
        ]
        return {
            "ids": [key for key, _value in items],
            "metadatas": [value["metadata"] for _key, value in items],
        }

    def add(self, ids, documents, embeddings, metadatas):
        for key, document, metadata in zip(ids, documents, metadatas):
            self.records[key] = {
                "document": document,
                "metadata": metadata,
            }

    def update(self, ids, metadatas):
        for key, metadata in zip(ids, metadatas):
            self.records[key]["metadata"] = metadata

    def delete(self, ids):
        for key in ids:
            self.records.pop(key, None)

    def count(self):
        return len(self.records)

    def query(self, **_kwargs):
        if self.query_result is not None:
            return self.query_result
        values = list(self.records.values())
        return {
            "documents": [[item["document"] for item in values]],
            "metadatas": [[item["metadata"] for item in values]],
            "distances": [[0.1 for _item in values]],
        }


class RAGTests(unittest.TestCase):
    def setUp(self):
        self.collection = FakeCollection()
        rag_service._embedder = FakeEmbedder()
        rag_service._collection = self.collection

    def test_split_text_prefers_paragraph_and_supports_overlap(self):
        text = "A" * 20 + "\n\n" + "B" * 20
        chunks = rag_service.split_text(
            text,
            chunk_size=25,
            chunk_overlap=5,
        )
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0], "A" * 20)
        self.assertTrue(chunks[1].startswith("A" * 5))

    def test_split_text_validates_configuration(self):
        with self.assertRaises(ValueError):
            rag_service.split_text("text", 100, 100)
        self.assertEqual(rag_service.split_text("   "), [])

    def test_chunk_id_is_stable_and_source_scoped(self):
        first = rag_service.build_chunk_id("a.txt", "same")
        second = rag_service.build_chunk_id("a.txt", "same")
        other_source = rag_service.build_chunk_id("b.txt", "same")
        self.assertEqual(first, second)
        self.assertNotEqual(first, other_source)

    def test_document_sync_adds_skips_and_deletes_old_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "docs.txt"
            path.write_text("第一版知识", encoding="utf-8")
            first = rag_service.load_docs_to_chroma(path)
            second = rag_service.load_docs_to_chroma(path)
            path.write_text("第二版知识", encoding="utf-8")
            third = rag_service.load_docs_to_chroma(path)

        self.assertEqual(first["added"], 1)
        self.assertEqual(second["skipped"], 1)
        self.assertEqual(third["added"], 1)
        self.assertEqual(third["deleted"], 1)
        only_record = next(iter(self.collection.records.values()))
        self.assertEqual(only_record["document"], "第二版知识")

    def test_empty_document_removes_old_source_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "docs.txt"
            path.write_text("旧知识", encoding="utf-8")
            rag_service.load_docs_to_chroma(path)
            path.write_text("", encoding="utf-8")
            stats = rag_service.load_docs_to_chroma(path)
        self.assertEqual(stats["deleted"], 1)
        self.assertEqual(self.collection.records, {})

    def test_retrieve_returns_source_and_filters_threshold(self):
        self.collection.records["id-1"] = {
            "document": "相关知识",
            "metadata": {"source": "docs.txt", "chunk_index": 1},
        }
        self.collection.query_result = {
            "documents": [["相关知识", "不相关知识"]],
            "metadatas": [[
                {"source": "docs.txt", "chunk_index": 1},
                {"source": "docs.txt", "chunk_index": 2},
            ]],
            "distances": [[0.1, 0.9]],
        }
        result = rag_service.retrieve_with_details(
            "问题",
            similarity_threshold=0.35,
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["text"], "相关知识")
        self.assertAlmostEqual(result[0]["similarity"], 0.9)

    def test_retrieve_handles_mismatched_result_lengths(self):
        self.collection.records["id-1"] = {
            "document": "知识",
            "metadata": {"source": "docs.txt", "chunk_index": 0},
        }
        self.collection.query_result = {
            "documents": [["知识", "多余文档"]],
            "metadatas": [[{"source": "docs.txt", "chunk_index": 0}]],
            "distances": [[0.1]],
        }
        result = rag_service.retrieve_with_details("问题")
        self.assertEqual(len(result), 1)


if __name__ == "__main__":
    unittest.main()
