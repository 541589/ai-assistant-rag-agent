import logging
from typing import Any

from config import API_KEY, LLM_TIMEOUT_SECONDS, MODEL, URL


logger = logging.getLogger(__name__)
_session: Any = None


class LLMServiceError(RuntimeError):
    """LLM 服务发生可预期错误。"""


def _get_requests() -> Any:
    global _session
    try:
        import requests
    except ImportError as error:
        raise LLMServiceError("缺少 requests 依赖") from error
    if _session is None:
        _session = requests.Session()
    return requests


def _validate_message(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise LLMServiceError("LLM 返回格式无效")

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMServiceError("LLM 返回中缺少 choices")

    choice = choices[0]
    if not isinstance(choice, dict):
        raise LLMServiceError("LLM 返回中的 choice 格式无效")

    message = choice.get("message")
    if not isinstance(message, dict):
        raise LLMServiceError("LLM 返回中缺少 message")

    if message.get("content") is None and not message.get("tool_calls"):
        raise LLMServiceError("LLM 没有返回有效内容")

    return message


def call_llm(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not API_KEY:
        logger.error("LLM 请求失败: missing_api_key")
        raise LLMServiceError("LLM 服务未配置 API Key")

    data: dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
    }
    if tools:
        data["tools"] = tools
        data["tool_choice"] = "auto"

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    requests = _get_requests()
    try:
        response = _session.post(
            URL,
            json=data,
            headers=headers,
            timeout=LLM_TIMEOUT_SECONDS,
        )
    except requests.Timeout as error:
        logger.error("LLM 请求失败: error_type=%s", type(error).__name__)
        raise LLMServiceError("LLM 请求超时，请稍后再试") from error
    except requests.RequestException as error:
        logger.error("LLM 请求失败: error_type=%s", type(error).__name__)
        raise LLMServiceError("LLM 网络连接失败，请稍后再试") from error

    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        logger.error(
            "LLM 请求失败: error_type=%s, status_code=%s, response=%s",
            type(error).__name__,
            response.status_code,
            response.text,
        )
        raise LLMServiceError(
            f"LLM 服务返回错误状态 {response.status_code}"
        ) from error

    try:
        payload = response.json()
    except ValueError as error:
        logger.error("LLM 请求失败: error_type=InvalidJSON")
        raise LLMServiceError("LLM 返回了非 JSON 数据") from error

    try:
        message = _validate_message(payload)
    except LLMServiceError:
        logger.error("LLM 请求失败: error_type=InvalidResponse")
        raise

    logger.info("LLM 请求成功")
    return message