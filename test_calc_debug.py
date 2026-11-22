
from unittest.mock import patch

from agent_service import run_agent


def fake_call_llm(messages, tools=None):
    if len(messages) == 1:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_001",
                    "type": "function",
                    "function": {
                        "name": "calc",
                        "arguments": '{"expr":"10+20"}'
                    }
                }
            ]
        }

    print("\nDEBUG messages:")
    for index, message in enumerate(messages):
        print(index, message)

    return {
        "role": "assistant",
        "content": "计算结果是30"
    }


messages = [
    {"role": "user", "content": "帮我计算10+20"}
]

with patch("agent_service.call_llm", side_effect=fake_call_llm):
    result = run_agent(messages, user_id="debug_user")

print("\n最终结果：", result)
