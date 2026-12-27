import asyncio
import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pydantic import ValidationError


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FakeFastAPI:
    def __init__(self, **_kwargs):
        pass

    def add_middleware(self, *_args, **_kwargs):
        pass

    def websocket(self, _path):
        return lambda function: function

    def get(self, _path):
        return lambda function: function

    def post(self, _path, **_kwargs):
        return lambda function: function


class FakeHTTPException(Exception):
    def __init__(self, status_code, detail):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class FakeWebSocket:
    def __init__(self, incoming, user_id="user-a", conversation_id="chat-1"):
        self.incoming = list(incoming)
        self.sent = []
        self.closed = None
        self.query_params = {
            "user_id": user_id,
            "conversation_id": conversation_id,
        }

    async def accept(self):
        pass

    async def receive_text(self):
        return self.incoming.pop(0)

    async def send_text(self, content):
        self.sent.append(content)

    async def close(self, code):
        self.closed = code


class WebSocketDisconnect(Exception):
    pass


def module(name, **members):
    result = types.ModuleType(name)
    for key, value in members.items():
        setattr(result, key, value)
    return result


def load_main():
    fastapi = module(
        "fastapi",
        FastAPI=FakeFastAPI,
        HTTPException=FakeHTTPException,
        WebSocket=FakeWebSocket,
        WebSocketDisconnect=WebSocketDisconnect,
    )
    modules = {
        "fastapi": fastapi,
        "fastapi.middleware": module("fastapi.middleware"),
        "fastapi.middleware.cors": module(
            "fastapi.middleware.cors",
            CORSMiddleware=object,
        ),
    }
    with patch.dict(sys.modules, modules):
        sys.modules.pop("main", None)
        return importlib.import_module("main")


class SmokeTests(unittest.TestCase):
    def test_main_imports_without_loading_rag_model(self):
        main = load_main()
        self.assertTrue(callable(main.websocket_endpoint))
        self.assertTrue(callable(main.health))

    def test_normal_websocket_reply_is_saved_with_scope(self):
        main = load_main()
        ws = FakeWebSocket(["你好", "exit"])
        history = []
        with (
            patch.object(main, "load_memory", return_value={}),
            patch.object(main, "load_history", return_value=history),
            patch.object(main, "generate_reply", return_value=("模拟回答", False)),
            patch.object(main, "save_history") as save_history,
        ):
            asyncio.run(main.websocket_endpoint(ws))

        self.assertEqual(ws.sent, ["模拟回答", "拜拜"])
        saved = save_history.call_args.args
        self.assertEqual(saved[1:], ("user-a", "chat-1"))
        self.assertEqual(saved[0][-1]["content"], "模拟回答")

    def test_blank_input_calls_neither_llm_nor_storage(self):
        main = load_main()
        ws = FakeWebSocket(["   ", "exit"])
        with (
            patch.object(main, "load_memory", return_value={}),
            patch.object(main, "load_history", return_value=[]),
            patch.object(main, "generate_reply") as generate_reply,
            patch.object(main, "save_history") as save_history,
        ):
            asyncio.run(main.websocket_endpoint(ws))

        self.assertEqual(ws.sent, ["请输入有效内容。", "拜拜"])
        generate_reply.assert_not_called()
        save_history.assert_not_called()

    def test_llm_error_does_not_save_history_or_break_connection(self):
        main = load_main()
        ws = FakeWebSocket(["你好", "exit"])
        with (
            patch.object(main, "load_memory", return_value={}),
            patch.object(main, "load_history", return_value=[]),
            patch.object(
                main,
                "generate_reply",
                side_effect=main.LLMServiceError("LLM 请求超时"),
            ),
            patch.object(main, "save_history") as save_history,
        ):
            asyncio.run(main.websocket_endpoint(ws))

        self.assertIn("系统错误", ws.sent[0])
        self.assertEqual(ws.sent[-1], "拜拜")
        save_history.assert_not_called()

    def test_missing_user_id_is_rejected_before_loading_data(self):
        main = load_main()
        ws = FakeWebSocket(["你好"], user_id="")
        with (
            patch.object(main, "load_memory") as load_memory,
            patch.object(main, "load_history") as load_history,
        ):
            asyncio.run(main.websocket_endpoint(ws))

        self.assertIn("user_id", ws.sent[0])
        self.assertEqual(ws.closed, 1008)
        load_memory.assert_not_called()
        load_history.assert_not_called()

    def test_normal_post_chat_returns_response_and_saves_history(self):
        main = load_main()
        request = main.ChatRequest(
            user_id="user-a",
            conversation_id="chat-1",
            message="  你好  ",
        )
        with (
            patch.object(main, "load_memory", return_value={}),
            patch.object(main, "load_history", return_value=[]),
            patch.object(main, "generate_reply", return_value=("模拟回答", False)),
            patch.object(main, "save_history") as save_history,
        ):
            response = asyncio.run(main.chat(request))

        self.assertEqual(response.content, "模拟回答")
        self.assertEqual(len(response.request_id), 12)
        saved = save_history.call_args.args
        self.assertEqual(saved[1:], ("user-a", "chat-1"))
        self.assertEqual(saved[0][0]["content"], "你好")

    def test_post_chat_request_validation(self):
        main = load_main()
        cases = [
            {"user_id": "bad id", "conversation_id": "chat", "message": "x"},
            {"user_id": "user", "conversation_id": "bad/id", "message": "x"},
            {"user_id": "user", "conversation_id": "chat", "message": "   "},
            {
                "user_id": "user",
                "conversation_id": "chat",
                "message": "x" * (main.MAX_USER_INPUT_CHARS + 1),
            },
        ]
        for payload in cases:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                main.ChatRequest(**payload)

    def test_post_llm_error_does_not_save_history(self):
        main = load_main()
        request = main.ChatRequest(
            user_id="user-a",
            conversation_id="chat-1",
            message="你好",
        )
        with (
            patch.object(main, "load_memory", return_value={}),
            patch.object(main, "load_history", return_value=[]),
            patch.object(
                main,
                "generate_reply",
                side_effect=main.LLMServiceError("私密内部错误"),
            ),
            patch.object(main, "save_history") as save_history,
        ):
            with self.assertRaises(FakeHTTPException) as raised:
                asyncio.run(main.chat(request))

        self.assertEqual(raised.exception.status_code, 503)
        self.assertNotIn("私密内部错误", raised.exception.detail)
        save_history.assert_not_called()

    def test_post_requests_keep_user_data_separate(self):
        main = load_main()
        requests = [
            main.ChatRequest(user_id="user-a", conversation_id="c1", message="A"),
            main.ChatRequest(user_id="user-b", conversation_id="c1", message="B"),
        ]

        def memory_for(user_id):
            return {"owner": user_id}

        def reply_for(_message, memory, _history, user_id):
            return f"{user_id}:{memory['owner']}", False
        with (
            patch.object(main, "load_memory", side_effect=memory_for),
            patch.object(main, "load_history", return_value=[]),
            patch.object(main, "generate_reply", side_effect=reply_for),
            patch.object(main, "save_history") as save_history,
        ):
            responses = [asyncio.run(main.chat(item)) for item in requests]

        self.assertEqual(
            [response.content for response in responses],
            ["user-a:user-a", "user-b:user-b"],
        )
        saved_scopes = [call.args[1:] for call in save_history.call_args_list]
        self.assertEqual(saved_scopes, [("user-a", "c1"), ("user-b", "c1")])


if __name__ == "__main__":
    unittest.main()
