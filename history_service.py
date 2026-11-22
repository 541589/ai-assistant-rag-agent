
import json
import logging
import sqlite3
from typing import Any

from config import MAX_STORED_MESSAGES
from storage_service import StorageError, get_connection


logger = logging.getLogger(__name__)
ALLOWED_ROLES = {"user", "assistant"}


def _validate_scope(user_id: str, conversation_id: str) -> None:
    if not user_id or not conversation_id:
        raise ValueError("user_id 和 conversation_id 不能为空")


def _clean_history(history: Any) -> list[dict[str, str]]:
    if not isinstance(history, list):
        return []

    cleaned: list[dict[str, str]] = []
    for message in history:
        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")
        if role in ALLOWED_ROLES and isinstance(content, str):
            cleaned.append({"role": role, "content": content})

    return cleaned[-MAX_STORED_MESSAGES:]


def load_history(
    user_id: str = "default",
    conversation_id: str = "default",
) -> list[dict[str, str]]:
    _validate_scope(user_id, conversation_id)

    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT messages_json
                FROM histories
                WHERE user_id = ? AND conversation_id = ?
                """,
                (user_id, conversation_id),
            ).fetchone()
    except sqlite3.Error as error:
        logger.error("历史读取失败: error_type=%s", type(error).__name__)
        raise StorageError("无法读取历史记录") from error

    if row is None:
        return []

    try:
        return _clean_history(json.loads(row["messages_json"]))
    except json.JSONDecodeError:
        logger.warning("历史数据损坏，已按空历史处理")
        return []


def save_history(
    history: list[dict[str, str]],
    user_id: str = "default",
    conversation_id: str = "default",
) -> None:
    _validate_scope(user_id, conversation_id)

    cleaned_history = _clean_history(history)
    messages_json = json.dumps(
        cleaned_history,
        ensure_ascii=False,
    )

    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO histories (
                    user_id, conversation_id, messages_json, updated_at
                )
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id, conversation_id) DO UPDATE SET
                    messages_json = excluded.messages_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (user_id, conversation_id, messages_json),
            )
    except sqlite3.Error as error:
        logger.error("历史保存失败: error_type=%s", type(error).__name__)
        raise StorageError("无法保存历史记录") from error

    logger.info("历史已保存: message_count=%s", len(cleaned_history))
