import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import agent_service


def tool_reply(call_id, expression):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "function": {
                "name": "calc",
                "arguments": f'{{"expr": "{expression}"}}',
            },
        }],
    }


class AgentTests(unittest.TestCase):
    def test_generate_reply_keeps_old_call_flow(self):
        memory = {"profile": {}, "preferences": [], "goals": [], "constraints": []}

        with (
            patch.object(agent_service, "retrieve_with_details", return_value=[]),
            patch.object(agent_service, "build_system_prompt", return_value="system"),
            patch.object(
                agent_service,
                "call_llm",
                return_value={"role": "assistant", "content": "回答"},
            ),
            patch.object(agent_service, "update_memory") as update_memory,
        ):
            update_memory.return_value = True

            result = agent_service.generate_reply(
                "你好",
                memory,
                [],
                "user-a",
            )

        self.assertEqual(result, ("回答", True))
        update_memory.assert_called_once_with("你好", memory, "user-a")

    def test_tool_error_is_sent_back_to_model(self):
        calls = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-1",
                    "function": {
                        "name": "missing",
                        "arguments": "{}",
                    },
                }],
            },
            {"role": "assistant", "content": "已处理工具错误"},
        ]
        llm = Mock(side_effect=calls)
        with patch.object(agent_service, "call_llm", llm):
            result = agent_service.run_agent([
                {"role": "user", "content": "测试"}],"yser")

        self.assertEqual(result["content"], "已处理工具错误")
        second_messages = llm.call_args_list[1].args[0]
        tool_messages = [
            item for item in second_messages if item["role"] == "tool"
        ]
        self.assertIn("工具执行失败", tool_messages[0]["content"])

    def test_missing_tool_call_id_stops_second_llm_call(self):
        missing_id = tool_reply("", "1+1")
        missing_id["tool_calls"][0].pop("id")
        llm = Mock(return_value=missing_id)
        with (
            patch.object(agent_service, "call_llm", llm),
            self.assertRaises(agent_service.LLMServiceError),
        ):
            agent_service.run_agent([{"role": "user", "content": "计算"}],"user_id")
        self.assertEqual(llm.call_count, 1)

    def test_repeated_tool_call_is_stopped(self):
        llm = Mock(side_effect=[
            tool_reply("call-1", "1+1"),
            tool_reply("call-2", "1+1"),
        ])
        with (
            patch.object(agent_service, "call_llm", llm),
            self.assertRaisesRegex(
                agent_service.LLMServiceError,
                "重复调用",
            ),
        ):
            agent_service.run_agent([{"role": "user", "content": "计算"}],"user_id")
        self.assertEqual(llm.call_count, 2)

    def test_agent_stops_after_max_tool_steps(self):
        llm = Mock(side_effect=[
            tool_reply("call-1", "1+1"),
            tool_reply("call-2", "2+2"),
            tool_reply("call-3", "3+3"),
            tool_reply("call-4", "4+4"),
        ])
        with (
            patch.object(agent_service, "call_llm", llm),
            self.assertRaisesRegex(
                agent_service.LLMServiceError,
                "最大执行步数",
            ),
        ):
            agent_service.run_agent([{"role": "user", "content": "连续计算"}],"user_id")
        self.assertEqual(llm.call_count, 4)


if __name__ == "__main__":
    unittest.main()
