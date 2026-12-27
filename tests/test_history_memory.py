import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import history_service
import memory_service
import storage_service


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        storage_service.DATABASE_PATH = (
            Path(self.temp_dir.name) / "assistant.db"
        )
        storage_service.initialize_database()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_history_isolated_by_user_and_conversation(self):
        history_service.save_history(
            [{"role": "user", "content": "用户甲"}],
            "user-a",
            "chat-1",
        )
        history_service.save_history(
            [{"role": "user", "content": "用户乙"}],
            "user-b",
            "chat-1",
        )

        result_a = history_service.load_history("user-a", "chat-1")
        result_b = history_service.load_history("user-b", "chat-1")
        self.assertEqual(result_a[0]["content"], "用户甲")
        self.assertEqual(result_b[0]["content"], "用户乙")
        self.assertEqual(
            history_service.load_history("user-a", "chat-2"),
            [],
        )

    def test_history_filters_invalid_roles_and_limits_size(self):
        messages = [
            {"role": "system", "content": "不能保存"},
            {"role": "user", "content": "1"},
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": "3"},
        ]
        with patch.object(history_service, "MAX_STORED_MESSAGES", 2):
            history_service.save_history(messages, "user-a", "chat")
            result = history_service.load_history("user-a", "chat")
        self.assertEqual([item["content"] for item in result], ["2", "3"])

    def test_memory_isolated_by_user(self):
        memory_a = memory_service.new_memory()
        memory_a["profile"]["city"] = "杭州"
        memory_service.save_memory(memory_a, "user-a")

        self.assertEqual(
            memory_service.load_memory("user-a")["profile"]["city"],
            "杭州",
        )
        self.assertEqual(
            memory_service.load_memory("user-b")["profile"]["city"],
            "",
        )

    def test_old_flat_memory_can_be_loaded(self):
        old_memory = {"name": "康", "city": "北京", "like": "Python"}
        with storage_service.get_connection() as connection:
            connection.execute(
                "INSERT INTO memories (user_id, memory_json) VALUES (?, ?)",
                ("old-user", json.dumps(old_memory, ensure_ascii=False)),
            )

        result = memory_service.load_memory("old-user")
        self.assertEqual(result["profile"]["name"], "康")
        self.assertEqual(result["profile"]["city"], "北京")
        self.assertEqual(result["preferences"], ["Python"])
        self.assertEqual(result["skills"], [])

    def test_memory_operations_add_update_remove_and_clear(self):
        memory = memory_service.new_memory()
        operations = [
            {
                "action": "set",
                "category": "profile",
                "key": "city",
                "value": "上海",
            },
            {
                "action": "add",
                "category": "preferences",
                "value": "简洁回答",
            },
        ]
        self.assertTrue(
            memory_service.apply_memory_operations(memory, operations)
        )
        self.assertEqual(memory["profile"]["city"], "上海")
        self.assertEqual(memory["preferences"], ["简洁回答"])

        remove_operations = [
            {
                "action": "remove",
                "category": "preferences",
                "value": "简洁回答",
            },
            {
                "action": "clear",
                "category": "profile",
                "key": "city",
            },
        ]
        self.assertTrue(
            memory_service.apply_memory_operations(
                memory,
                remove_operations,
            )
        )
        self.assertEqual(memory["profile"]["city"], "")
        self.assertEqual(memory["preferences"], [])

    def test_invalid_memory_operations_are_ignored(self):
        memory = memory_service.new_memory()
        changed = memory_service.apply_memory_operations(
            memory,
            [{"action": "set", "category": "admin", "value": "x"}],
        )
        self.assertFalse(changed)
        self.assertEqual(memory, memory_service.new_memory())

    def test_update_memory_uses_natural_language_extraction(self):
        operations = [{
            "action": "set",
            "category": "profile",
            "key": "city",
            "value": "深圳",
        }]
        memory = memory_service.new_memory()
        with patch.object(
            memory_service,
            "extract_memory_operations",
            return_value=operations,
        ):
            updated = memory_service.update_memory(
                "最近搬到深圳工作了",
                memory,
                "user-a",
            )

        self.assertTrue(updated)
        loaded = memory_service.load_memory("user-a")
        self.assertEqual(loaded["profile"]["city"], "深圳")

    def test_memory_extraction_failure_does_not_break_chat(self):
        memory = memory_service.new_memory()
        with patch.object(
            memory_service,
            "extract_memory_operations",
            side_effect=ValueError("bad model output"),
        ):
            updated = memory_service.update_memory(
                "普通消息",
                memory,
                "user-a",
            )
        self.assertFalse(updated)
        self.assertEqual(memory, memory_service.new_memory())

    def test_obvious_non_memory_skips_llm_extraction(self):
        memory = memory_service.new_memory()
        with patch.object(
            memory_service,
            "extract_memory_operations",
        ) as extract:
            self.assertFalse(
                memory_service.update_memory("你好", memory, "user-a")
            )
            self.assertFalse(
                memory_service.update_memory(
                    "1+1 等于多少？",
                    memory,
                    "user-a",
                )
            )
            self.assertFalse(
                memory_service.update_memory(
                    "Python 是什么",
                    memory,
                    "user-a",
                )
            )
        extract.assert_not_called()

    def test_long_term_signals_use_llm_extraction(self):
        memory = memory_service.new_memory()
        with patch.object(
            memory_service,
            "extract_memory_operations",
            return_value=[],
        ) as extract:
            memory_service.update_memory("以后叫我康", memory, "user-a")
            memory_service.update_memory("最近搬到深圳了", memory, "user-a")
        self.assertEqual(extract.call_count, 2)

    def test_skills_are_saved_and_isolated_by_user(self):
        memory = memory_service.new_memory()
        operations = [{
            "action": "add",
            "category": "skills",
            "value": "RAG 和 Agent",
        }]
        with patch.object(
            memory_service,
            "extract_memory_operations",
            return_value=operations,
        ):
            updated = memory_service.update_memory(
                "我最近在学习 RAG 和 Agent",
                memory,
                "user-a",
            )

        self.assertTrue(updated)
        self.assertEqual(
            memory_service.load_memory("user-a")["skills"],
            ["RAG 和 Agent"],
        )
        self.assertEqual(memory_service.load_memory("user-b")["skills"], [])

    def test_sensitive_operations_are_not_saved(self):
        memory = memory_service.new_memory()
        operations = [
            {
                "action": "add",
                "category": "preferences",
                "value": "API Key 是 sk-TESTONLY0000000000000000",
            },
            {
                "action": "set",
                "category": "profile",
                "key": "name",
                "value": "密码是 123456",
            },
        ]
        changed = memory_service.apply_memory_operations(memory, operations)
        self.assertFalse(changed)
        self.assertEqual(memory, memory_service.new_memory())


if __name__ == "__main__":
    unittest.main()
