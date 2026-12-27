import asyncio
import logging
import re
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from agent_service import generate_reply
from config import (
    ALLOWED_ORIGINS,
    MAX_USER_INPUT_CHARS,
)
from history_service import load_history, save_history
from llm_service import LLMServiceError
from memory_service import load_memory
from rag_service import load_docs_to_chroma
from schemas import ChatRequest, ChatResponse
from storage_service import StorageError, initialize_database


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
SCOPE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_database()
    await asyncio.to_thread(load_docs_to_chroma)
    yield


app = FastAPI(title="AI 助手", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(ALLOWED_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_scope(ws: WebSocket) -> tuple[str, str]:
    user_id = (ws.query_params.get("user_id") or "").strip()
    conversation_id = (
        ws.query_params.get("conversation_id") or "default"
    ).strip()

    if not SCOPE_PATTERN.fullmatch(user_id):
        raise ValueError("user_id 必须是 1～64 位字母、数字、下划线或横线")
    if not SCOPE_PATTERN.fullmatch(conversation_id):
        raise ValueError(
            "conversation_id 必须是 1～64 位字母、数字、下划线或横线"
        )
    return user_id, conversation_id



async def _process_message(
    message: str,
    memory: dict,
    history: list[dict[str, str]],
    user_id: str,
    conversation_id: str,
) -> tuple[str, bool]:

    reply, memory_updated = await asyncio.to_thread(
        generate_reply,
        message,
        memory,
        history,
        user_id,
    )

    new_history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]

    await asyncio.to_thread(
        save_history,
        new_history,
        user_id,
        conversation_id,
    )

    history[:] = new_history

    return reply, memory_updated


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    request_id = uuid4().hex[:12]
    try:
        memory = await asyncio.to_thread(load_memory, request.user_id)
        history = await asyncio.to_thread(
            load_history,
            request.user_id,
            request.conversation_id,
        )
        reply,memory_updated = await _process_message(
            request.message,
            memory,
            history,
            request.user_id,
            request.conversation_id,
        )
    except LLMServiceError:
        logger.warning("HTTP 对话失败: request_id=%s, error_type=LLMServiceError", request_id)
        raise HTTPException(503, "模型服务暂时不可用，请稍后重试。") from None
    except StorageError:
        logger.warning("HTTP 对话失败: request_id=%s, error_type=StorageError", request_id)
        raise HTTPException(500, "数据服务暂时不可用，请稍后重试。") from None
    except Exception as error:
        logger.exception(
            "HTTP 对话异常: request_id=%s, error_type=%s",
            request_id,
            type(error).__name__,
        )
        raise HTTPException(500, "系统暂时无法处理请求，请稍后再试。") from None

    logger.info("HTTP 消息处理完成: request_id=%s", request_id)
    return ChatResponse(request_id=request_id, content=reply,memory_updated=memory_updated)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()

    try:
        user_id, conversation_id = _get_scope(ws)
        memory = load_memory(user_id)
        history = load_history(user_id, conversation_id)
    except (ValueError, StorageError) as error:
        logger.warning(
            "WebSocket 初始化失败: error_type=%s",
            type(error).__name__,
        )
        await ws.send_text(f"系统错误：{error}")
        await ws.close(code=1008)
        return

    logger.info(
        "WebSocket 已建立: conversation_id=%s",
        conversation_id,
    )

    try:
        while True:
            user_input = (await ws.receive_text()).strip()
            if user_input in {"退出", "exit"}:
                await ws.send_text("拜拜")
                break
            if not user_input:
                await ws.send_text("请输入有效内容。")
                continue
            if len(user_input) > MAX_USER_INPUT_CHARS:
                await ws.send_text("输入内容过长，请缩短后重试。")
                continue

            request_id = uuid4().hex[:12]
            try:
                reply, memory_updated = await _process_message(
                    user_input,
                    memory,
                    history,
                    user_id,
                    conversation_id,
                )
            except LLMServiceError as error:
                logger.warning(
                    "消息处理失败: request_id=%s, error_type=%s",
                    request_id,
                    type(error).__name__,
                )
                await ws.send_text(f"系统错误：{error}")
                continue
            except Exception as error:
                logger.exception(
                    "消息处理异常: request_id=%s, error_type=%s",
                    request_id,
                    type(error).__name__,
                )
                await ws.send_text("系统暂时无法处理请求，请稍后再试。")
                continue

            await ws.send_text(reply)
            logger.info("消息处理完成: request_id=%s", request_id)

    except WebSocketDisconnect:
        logger.info("WebSocket 已断开: conversation_id=%s", conversation_id)
    finally:
        logger.info("WebSocket 会话结束: conversation_id=%s", conversation_id)


@app.get("/")
def home() -> dict[str, str]:
    return {"status": "ok", "message": "AI 助手运行中"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


