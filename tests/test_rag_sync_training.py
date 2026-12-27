"""第一轮实战：验证 RAG 重复同步是否会再次向量化。

在含有 rag_service.py 的项目根目录运行：
    python -m unittest test_rag_sync_training -v

使用 Mock，不调用真实 Embedding 模型，也不读写真实 ChromaDB。
"""

import hashlib
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import rag_service


class TestRagSync(unittest.TestCase):
    def test_same_document_twice(self):
        # 准备一份小文档，确保它只会被切成一个文档块。
        document = "公司知识库：客服工作时间为周一至周五。"
        path = "training_docs.txt"  # 无须真实创建该文件。
        source = str(Path(path).resolve())
        chunk_id = rag_service.build_chunk_id(source, document)
        metadata = {
            "source": source,
            "chunk_index": 0,
            "content_hash": hashlib.sha256(document.encode()).hexdigest(),
            "char_count": len(document),
        }

        # 模拟 ChromaDB：第一次查询是空库，第二次查询已存在这个块。
        fake_db = MagicMock()
        fake_db.get.side_effect = [
            {"ids": [], "metadatas": []},
            {"ids": [chunk_id], "metadatas": [metadata]},
        ]

        # 模拟向量模型；测试中不会真正下载或加载模型。
        fake_embedder = MagicMock()
        fake_embedder.encode.return_value.tolist.return_value = [[0.1, 0.2]]

        with (
            patch.object(rag_service, "initialize_rag"),
            patch.object(rag_service, "read_document", return_value=document),
            patch.object(rag_service, "_collection", fake_db),
            patch.object(rag_service, "_embedder", fake_embedder),
        ):
            first = rag_service.load_docs_to_chroma(path)
            second = rag_service.load_docs_to_chroma(path)

        # 我们要验证的，不只是结果，还包括模型是否被重复调用。
        self.assertEqual(first["added"], 1)
        self.assertEqual(second["added"], 0)
        self.assertEqual(second["skipped"], 1)
        self.assertEqual(fake_embedder.encode.call_count,1 )
        self.assertEqual(fake_db.add.call_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
