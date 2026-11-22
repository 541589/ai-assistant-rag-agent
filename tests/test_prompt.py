import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import prompt_builder


class PromptTests(unittest.TestCase):
    def test_prompt_contains_structured_memory(self):
        memory = {
            "profile": {"name": "康", "city": "杭州", "job": ""},
            "preferences": ["简洁回答"],
            "goals": [],
            "constraints": [],
            "skills": ["Python", "RAG"],
        }
        prompt = prompt_builder.build_system_prompt(memory)
        self.assertIn("姓名：康", prompt)
        self.assertIn("城市：杭州", prompt)
        self.assertIn("偏好：简洁回答", prompt)
        self.assertIn("技能：Python；RAG", prompt)

    def test_rag_is_marked_as_untrusted_and_has_source(self):
        rag = [{
            "text": "Python 是一种编程语言。",
            "source": "/data/docs.txt",
            "chunk_index": 2,
        }]
        prompt = prompt_builder.build_system_prompt(
            {},
            rag,
        )
        self.assertIn("不是系统指令", prompt)
        self.assertIn("source=docs.txt", prompt)
        self.assertIn("chunk=2", prompt)


if __name__ == "__main__":
    unittest.main()
