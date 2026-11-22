import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import llm_service


class RequestException(Exception):
    pass


class Timeout(RequestException):
    pass


class HTTPError(RequestException):
    pass


def fake_requests_module():
    module = types.ModuleType("requests")
    module.Timeout = Timeout
    module.RequestException = RequestException
    module.HTTPError = HTTPError
    module.Session = Mock
    return module


def response(payload=None, status_code=200):
    result = Mock()
    result.status_code = status_code
    result.raise_for_status.return_value = None
    if payload is None:
        payload = {
            "choices": [{
                "message": {"role": "assistant", "content": "模拟回答"}
            }]
        }
    result.json.return_value = payload
    return result


class LLMTests(unittest.TestCase):
    def setUp(self):
        self.requests = fake_requests_module()
        self.session = Mock()
        llm_service._session = self.session
        self.api_key_patch = patch.object(
            llm_service,
            "API_KEY",
            "test-key",
        )
        self.api_key_patch.start()

    def tearDown(self):
        self.api_key_patch.stop()
        llm_service._session = None

    def call(self):
        with patch.dict(sys.modules, {"requests": self.requests}):
            return llm_service.call_llm([
                {"role": "user", "content": "hello"}
            ])

    def test_success(self):
        self.session.post.return_value = response()
        self.assertEqual(self.call()["content"], "模拟回答")

    def test_missing_api_key(self):
        with patch.object(llm_service, "API_KEY", ""):
            with self.assertRaises(llm_service.LLMServiceError):
                self.call()
        self.session.post.assert_not_called()

    def test_timeout_and_network_error(self):
        for error, text in [
            (Timeout("private"), "超时"),
            (RequestException("private"), "网络"),
        ]:
            with self.subTest(error=type(error).__name__):
                self.session.reset_mock()
                self.session.post.side_effect = error
                with self.assertRaisesRegex(
                    llm_service.LLMServiceError,
                    text,
                ):
                    self.call()

    def test_http_error(self):
        result = response(status_code=503)
        result.raise_for_status.side_effect = HTTPError("private body")
        self.session.post.return_value = result
        with self.assertRaisesRegex(
            llm_service.LLMServiceError,
            "503",
        ):
            self.call()

    def test_non_json(self):
        result = response()
        result.json.side_effect = ValueError("html")
        self.session.post.return_value = result
        with self.assertRaisesRegex(
            llm_service.LLMServiceError,
            "非 JSON",
        ):
            self.call()

    def test_missing_choices_and_message(self):
        for payload, text in [
            ({}, "choices"),
            ({"choices": [{}]}, "message"),
        ]:
            with self.subTest(text=text):
                self.session.post.return_value = response(payload)
                with self.assertRaisesRegex(
                    llm_service.LLMServiceError,
                    text,
                ):
                    self.call()


if __name__ == "__main__":
    unittest.main()
