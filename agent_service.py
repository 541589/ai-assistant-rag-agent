import json
from typing import Any

from config import MAX_ROUNDS, MAX_TOOL_STEPS,MAX_TOTAL_TOOL_CALLS,MAX_TOOL_CALLS_PER_ROUND
from llm_service import LLMServiceError, call_llm
from memory_service import update_memory
from prompt_builder import build_system_prompt
from rag_service import retrieve_with_details
from tools_service import TOOL_SCHEMAS, execute_tool_call


def _build_tool_message(result: dict[str, Any]) -> dict[str, str]:
    call_id = result.get("tool_call_id")
    if not isinstance(call_id, str) or not call_id:
        raise LLMServiceError("LLM 返回的工具调用缺少有效 id")

    content = str(result.get("content", ""))
    if not result.get("ok"):
        code = result.get("error_code", "unknown")
        content = f"工具执行失败（{code}）：{content}"
    return {"role": "tool", "tool_call_id": call_id, "content": content} 


def _tool_signature(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function")
    value = function if isinstance(function, dict) else tool_call
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def run_agent(
    messages: list[dict[str, Any]],
    user_id: str,
) -> dict[str, Any]:
    
    reply = call_llm(messages, tools=TOOL_SCHEMAS)
    used_calls: set[str] = set()
    total_tool_calls = 0   

    for _step in range(MAX_TOOL_STEPS):
        tool_calls = reply.get("tool_calls")
        if not tool_calls:
            return reply
        if not isinstance(tool_calls, list):
            raise LLMServiceError("LLM 返回的工具调用格式无效")
        if len(tool_calls) > MAX_TOOL_CALLS_PER_ROUND:
            raise LLMServiceError("单轮工具调用次数超过限制")
        
        messages.append(reply)
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                raise LLMServiceError("LLM 返回的工具调用格式无效")
            signature = _tool_signature(tool_call)
            if signature in used_calls:
                raise LLMServiceError("LLM 重复调用相同工具，已停止执行")
            used_calls.add(signature)
            if total_tool_calls >= MAX_TOTAL_TOOL_CALLS:
                raise LLMServiceError("工具调用总次数超过限制")
            messages.append(_build_tool_message(execute_tool_call(tool_call,user_id)))
            total_tool_calls += 1

        reply = call_llm(messages, tools=TOOL_SCHEMAS)

    if reply.get("tool_calls"):
        raise LLMServiceError("工具调用超过最大执行步数")
    return reply


def generate_reply(
    user_input: str,
    memory: dict[str, Any],
    history: list[dict[str, str]],
    user_id: str = "default",
) -> tuple[str, bool]:
    
    rag = retrieve_with_details(user_input)
    system = build_system_prompt(memory, rag)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        *history[-MAX_ROUNDS * 2:],
        {"role": "user", "content": user_input},
    ]

    reply = run_agent(messages,user_id).get("content")
    if not isinstance(reply, str) or not reply.strip():
        raise LLMServiceError("LLM 没有返回有效回答")

    memory_updated = update_memory(user_input, memory, user_id)
    return reply.strip(),memory_updated
