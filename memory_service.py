import copy
import json
import logging
import re
import sqlite3
from typing import Any

from config import (
    MEMORY_EXTRACTION_ENABLED,
    MEMORY_MAX_ITEMS,
    MEMORY_MAX_VALUE_CHARS,
)
from llm_service import LLMServiceError, call_llm
from storage_service import StorageError, get_connection


logger = logging.getLogger(__name__)
PROFILE_KEYS = {"name", "city", "job"}
LIST_KEYS = {"preferences", "goals", "constraints", "skills"}
EMPTY_MEMORY = {
    "profile": {"name": "", "city": "", "job": ""},
    "preferences": [],
    "goals": [],
    "constraints": [],
    "skills": [],
}

MEMORY_SIGNALS = re.compile(
    r"(?:我叫|叫我|称呼我|我的名字|我住|搬到|来自|居住|"
    r"定居|我在.+工作|我的职业|我是.+(?:工程师|开发|设计师|学生)|"
    r"我喜欢|我不喜欢|我偏好|我希望|我的目标|我打算|我计划|"
    r"正在学|最近在学|我会(?:使用|写|做|开发|编程)|我学过|我掌握|"
    r"我熟悉|我擅长|我的技能|以后|记住|长期|我习惯|请不要|必须)"
)
OBVIOUS_NON_MEMORY = re.compile(
    r"^(?:你好|您好|嗨|hi|hello|谢谢|感谢|好的|好|嗯|继续|"
    r"下一步|再来|明白了|知道了)[。！!?？\s]*$",
    re.IGNORECASE,
)
SENSITIVE_VALUE = re.compile(
    r"(?:密码|password|api[\s_-]*key|token|令牌|密钥|secret|"
    r"验证码|身份证|银行卡|cvv|sk-[A-Za-z0-9_-]{12,})",
    re.IGNORECASE,
)

MEMORY_EXTRACTION_PROMPT = """
你负责从用户原话中提取值得长期保存的明确事实。
不要推测，不要保存临时问题、情绪、密码、密钥或敏感隐私。
只返回 JSON，不要解释：
{"operations": [
  {"action": "set", "category": "profile", "key": "name|city|job", "value": "内容"},
  {"action": "add", "category": "preferences|goals|constraints|skills", "value": "内容"},
  {"action": "remove", "category": "preferences|goals|constraints|skills", "value": "内容"},
  {"action": "clear", "category": "profile", "key": "name|city|job"}
]}
严禁保存密码、API Key、Token、身份证号、银行卡信息、临时验证码、
一次性任务、暂时情绪和无关聊天内容。
如果没有需要保存或删除的内容，返回 {"operations": []}。
"""


def _may_contain_long_term_memory(user_input: str) -> bool:
    text = user_input.strip()
    if not text or OBVIOUS_NON_MEMORY.fullmatch(text):
        return False
    if re.fullmatch(
        r"[\d\s+\-*/().]+(?:等于多少|是多少)?[?？]?",
        text,
    ):
        return False
    if MEMORY_SIGNALS.search(text):
        return True
    if text.endswith(("?", "？")) or re.search(
        r"(?:是什么|为什么|怎么|如何|多少|哪里|哪个|谁|吗|呢|"
        r"能不能|可不可以)[?？]?$",
        text,
    ):
        return False
    return True


def _is_sensitive_value(value: str) -> bool:
    if SENSITIVE_VALUE.search(value):
        return True
    digits = re.sub(r"\D", "", value)
    return 15 <= len(digits) <= 19


def new_memory() -> dict[str, Any]:
    return copy.deepcopy(EMPTY_MEMORY)


def _normalize_memory(data: Any) -> dict[str, Any]:
    memory = new_memory()
    if not isinstance(data, dict):
        return memory

    profile = data.get("profile")
    if isinstance(profile, dict):
        for key in PROFILE_KEYS:
            value = profile.get(key)
            if isinstance(value, str):
                memory["profile"][key] = value[:MEMORY_MAX_VALUE_CHARS]
    else:
        for key in PROFILE_KEYS:
            value = data.get(key)
            if isinstance(value, str):
                memory["profile"][key] = value[:MEMORY_MAX_VALUE_CHARS]

    for category in LIST_KEYS:
        values = data.get(category, [])
        if isinstance(values, list):
            memory[category] = [
                value[:MEMORY_MAX_VALUE_CHARS]
                for value in values
                if isinstance(value, str) and value.strip()
            ][:MEMORY_MAX_ITEMS]

    old_like = data.get("like")
    if isinstance(old_like, str) and old_like.strip():
        memory["preferences"].append(old_like[:MEMORY_MAX_VALUE_CHARS])

    return memory


def load_memory(user_id: str = "default") -> dict[str, Any]:
    if not user_id:
        raise ValueError("user_id 不能为空")

    try:
        with get_connection() as connection:
            row = connection.execute(
                "SELECT memory_json FROM memories WHERE user_id = ?",
                (user_id,),
            ).fetchone()
    except sqlite3.Error as error:
        logger.error("记忆读取失败: error_type=%s", type(error).__name__)
        raise StorageError("无法读取用户记忆") from error

    if row is None:
        return new_memory()

    try:
        return _normalize_memory(json.loads(row["memory_json"]))
    except json.JSONDecodeError:
        logger.warning("记忆数据损坏，已按空记忆处理")
        return new_memory()


def save_memory(
    memory: dict[str, Any],
    user_id: str = "default",
) -> None:
    if not user_id:
        raise ValueError("user_id 不能为空")

    memory_json = json.dumps(
        _normalize_memory(memory),
        ensure_ascii=False,
    )
    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO memories (user_id, memory_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    memory_json = excluded.memory_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (user_id, memory_json),
            )
    except sqlite3.Error as error:
        logger.error("记忆保存失败: error_type=%s", type(error).__name__)
        raise StorageError("无法保存用户记忆") from error


def _parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.removeprefix("```json").removeprefix("```")
        stripped = stripped.removesuffix("```").strip()

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("记忆抽取结果不是 JSON 对象")

    payload = json.loads(stripped[start:end + 1])
    if not isinstance(payload, dict):
        raise ValueError("记忆抽取结果格式无效")
    return payload


def extract_memory_operations(user_input: str) -> list[dict[str, Any]]:
    messages = [
        {"role": "system", "content": MEMORY_EXTRACTION_PROMPT},
        {"role": "user", "content": user_input},
    ]
    response = call_llm(messages)
    content = response.get("content")
    if not isinstance(content, str):
        raise ValueError("记忆抽取没有返回文本")
    
    operations = _parse_json_object(content).get("operations", [])
    if not isinstance(operations, list):
        raise ValueError("记忆 operations 必须是列表")
    return [item for item in operations if isinstance(item, dict)]


def apply_memory_operations(
    memory: dict[str, Any],
    operations: list[dict[str, Any]],
) -> bool:
    changed = False
    for operation in operations:
        action = operation.get("action")
        category = operation.get("category")
        key = operation.get("key")
        value = operation.get("value")
        if action in {"set", "clear"} and category == "profile":
            if key not in PROFILE_KEYS:
                continue
            new_value = "" if action == "clear" else value
            if not isinstance(new_value, str):
                continue
            new_value = new_value.strip()[:MEMORY_MAX_VALUE_CHARS]
            if new_value and _is_sensitive_value(new_value):
                continue
            if memory["profile"][key] != new_value:
                memory["profile"][key] = new_value
                changed = True
            continue

        if category not in LIST_KEYS or action not in {"add", "remove"}:
            continue
        if not isinstance(value, str) or not value.strip():
            continue

        value = value.strip()[:MEMORY_MAX_VALUE_CHARS]
        if _is_sensitive_value(value):
            continue
        items: list[str] = memory[category]
        match = next(
            (item for item in items if item.casefold() == value.casefold()),
            None,
        )
        if action == "add" and match is None and len(items) < MEMORY_MAX_ITEMS:
            items.append(value)
            changed = True
        elif action == "remove" and match is not None:
            items.remove(match)
            changed = True

    return changed


def update_memory(
    user_input: str,
    memory: dict[str, Any],
    user_id: str = "default",
) -> bool:
    if (
        not MEMORY_EXTRACTION_ENABLED
        or not _may_contain_long_term_memory(user_input)
    ):
        return False

    try:
        operations = extract_memory_operations(user_input)
        changed = apply_memory_operations(memory, operations)
        if changed:
            save_memory(memory, user_id)
        logger.info(
            "记忆处理完成: operation_count=%s, updated=%s",
            len(operations),
            changed,
        )
        return changed
    except (LLMServiceError, ValueError, TypeError, StorageError) as error:
        logger.warning(
            "记忆处理失败但不影响对话: error_type=%s",
            type(error).__name__,
        )
        return False


