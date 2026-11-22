import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools_service


def make_call(name, arguments, call_id="call-1"):
    result = {
        "function": {"name": name, "arguments": arguments},
    }
    if call_id is not None:
        result["id"] = call_id
    return result


class ToolTests(unittest.TestCase):
    def test_calc_success(self):
        result = tools_service.execute_tool_call(
            make_call("calc", json.dumps({"expr": "(2+5)*4"}))
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["content"], "28")

    def test_calc_supports_unary_negative_and_decimal(self):
        negative = tools_service.calc({"expr": "-2+5"})
        decimal = tools_service.calc({"expr": "1.5*2"})
        self.assertEqual(negative, "3")
        self.assertEqual(decimal, "3.0")

    def test_calc_rejects_unsafe_ast_syntax(self):
        cases = ["2**8", "sum(1)", "value+1", "(1).__class__"]
        for expression in cases:
            with self.subTest(expression=expression):
                result = tools_service.execute_tool_call(
                    make_call("calc", json.dumps({"expr": expression}))
                )
                self.assertFalse(result["ok"])
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools_service


TEST_USER_ID = "u001"


def make_call(name, arguments, call_id="call-1"):
    result = {
        "function": {
            "name": name,
            "arguments": arguments,
        },
    }

    if call_id is not None:
        result["id"] = call_id

    return result


class ToolTests(unittest.TestCase):

    def test_calc_success(self):
        result = tools_service.execute_tool_call(
            make_call(
                "calc",
                json.dumps({"expr": "(2+5)*4"}),
            ),
            TEST_USER_ID,
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["content"], "28")

    def test_calc_supports_unary_negative_and_decimal(self):
        negative = tools_service.calc({"expr": "-2+5"})
        decimal = tools_service.calc({"expr": "1.5*2"})

        self.assertEqual(negative, "3")
        self.assertEqual(decimal, "3.0")

    def test_calc_rejects_unsafe_ast_syntax(self):
        cases = [
            "2**8",
            "sum(1)",
            "value+1",
            "(1).__class__",
        ]

        for expression in cases:
            with self.subTest(expression=expression):
                result = tools_service.execute_tool_call(
                    make_call(
                        "calc",
                        json.dumps({"expr": expression}),
                    ),
                    TEST_USER_ID,
                )

                self.assertFalse(result["ok"])

    def test_calc_never_uses_builtin_eval(self):
        with patch(
            "builtins.eval",
            side_effect=AssertionError("eval called"),
        ):
            result = tools_service.calc(
                {"expr": "(8-3)/2"}
            )

        self.assertEqual(result, "2.5")

    def test_calc_controls_invalid_inputs(self):
        cases = [
            "10/0",
            "2**8",
            "1++2",
            "(" * 11 + "1" + ")" * 11,
        ]

        for expression in cases:
            with self.subTest(expression=expression):
                result = tools_service.execute_tool_call(
                    make_call(
                        "calc",
                        json.dumps({"expr": expression}),
                    ),
                    TEST_USER_ID,
                )

                self.assertFalse(result["ok"])

    def test_calc_rejects_long_input(self):
        expression = "1+" * 50 + "1"

        result = tools_service.execute_tool_call(
            make_call(
                "calc",
                json.dumps({"expr": expression}),
            ),
            TEST_USER_ID,
        )

        self.assertFalse(result["ok"])
        self.assertIn("100", result["content"])

    def test_missing_tool_call_id(self):
        result = tools_service.execute_tool_call(
            make_call(
                "calc",
                "{}",
                None,
            ),
            TEST_USER_ID,
        )

        self.assertEqual(
            result["error_code"],
            "missing_tool_call_id",
        )
        self.assertEqual(
            result["tool_call_id"],
            "",
        )

    def test_missing_function_and_name(self):
        missing_function = tools_service.execute_tool_call(
            {
                "id": "call-1",
            },
            TEST_USER_ID,
        )

        missing_name = tools_service.execute_tool_call(
            {
                "id": "call-1",
                "function": {
                    "arguments": "{}",
                },
            },
            TEST_USER_ID,
        )

        self.assertEqual(
            missing_function["error_code"],
            "missing_function",
        )

        self.assertEqual(
            missing_name["error_code"],
            "missing_tool_name",
        )

    def test_arguments_must_be_json_object_string(self):
        not_string = tools_service.execute_tool_call(
            make_call(
                "calc",
                {"expr": "1+1"},
            ),
            TEST_USER_ID,
        )

        bad_json = tools_service.execute_tool_call(
            make_call(
                "calc",
                "{bad",
            ),
            TEST_USER_ID,
        )

        not_object = tools_service.execute_tool_call(
            make_call(
                "calc",
                "[]",
            ),
            TEST_USER_ID,
        )

        self.assertEqual(
            not_string["error_code"],
            "invalid_arguments_type",
        )

        self.assertEqual(
            bad_json["error_code"],
            "invalid_arguments_json",
        )

        self.assertEqual(
            not_object["error_code"],
            "invalid_arguments",
        )

    def test_unknown_tool(self):
        result = tools_service.execute_tool_call(
            make_call(
                "missing",
                "{}",
            ),
            TEST_USER_ID,
        )

        self.assertEqual(
            result["error_code"],
            "unknown_tool",
        )

    def test_get_user_profile_success(self):
        fake_memory = {
            "profile": {
                "name": "康",
                "city": "郑州",
                "job": "AI短剧",
            }
        }

        with patch.object(
            tools_service,
            "load_memory",
            return_value=fake_memory,
        ) as load_memory:

            result = tools_service.get_user_profile(
                {},
                TEST_USER_ID,
            )

        data = json.loads(result)

        self.assertEqual(
            data["name"],
            "康",
        )
        self.assertEqual(
            data["city"],
            "郑州",
        )
        self.assertEqual(
            data["job"],
            "AI短剧",
        )

        load_memory.assert_called_once_with(
            TEST_USER_ID
        )

    def test_get_user_profile_receives_backend_user_id(self):
        fake_memory = {
            "profile": {
                "name": "康",
                "city": "",
                "job": "",
            }
        }

        with patch.object(
            tools_service,
            "load_memory",
            return_value=fake_memory,
        ) as load_memory:

            result = tools_service.execute_tool_call(
                make_call(
                    "get_user_profile",
                    "{}",
                ),
                TEST_USER_ID,
            )

        self.assertTrue(result["ok"])

        load_memory.assert_called_once_with(
            TEST_USER_ID
        )

    def test_tool_internal_exception_is_controlled(self):
        def explode(_arguments):
            raise RuntimeError("private detail")

        tools_service.TOOLS["explode"] = explode

        try:
            result = tools_service.execute_tool_call(
                make_call(
                    "explode",
                    "{}",
                ),
                TEST_USER_ID,
            )
        finally:
            tools_service.TOOLS.pop(
                "explode",
                None,
            )

        self.assertEqual(
            result["error_code"],
            "tool_execution_error",
        )

        self.assertNotIn(
            "private detail",
            result["content"],
        )

    def test_registered_tools(self):
        names = {
            schema["function"]["name"]
            for schema in tools_service.TOOL_SCHEMAS
        }

        self.assertEqual(
            names,
            {
                "calc",
                "web_search",
                "get_user_profile",
            },
        )


if __name__ == "__main__":
    unittest.main()
    def test_calc_never_uses_builtin_eval(self):
        with patch("builtins.eval", side_effect=AssertionError("eval called")):
            result = tools_service.calc({"expr": "(8-3)/2"})
        self.assertEqual(result, "2.5")

    def test_calc_controls_invalid_inputs(self):
        cases = ["10/0", "2**8", "1++2", "(" * 11 + "1" + ")" * 11]
        for expression in cases:
            with self.subTest(expression=expression):
                result = tools_service.execute_tool_call(
                    make_call("calc", json.dumps({"expr": expression}))
                )
                self.assertFalse(result["ok"])

    def test_calc_rejects_long_input(self):
        expression = "1+" * 50 + "1"
        result = tools_service.execute_tool_call(
            make_call("calc", json.dumps({"expr": expression}))
        )
        self.assertFalse(result["ok"])
        self.assertIn("100", result["content"])

    def test_missing_tool_call_id(self):
        result = tools_service.execute_tool_call(
            make_call("calc", "{}", None)
        )
        self.assertEqual(result["error_code"], "missing_tool_call_id")
        self.assertEqual(result["tool_call_id"], "")

    def test_missing_function_and_name(self):
        missing_function = tools_service.execute_tool_call({"id": "call-1"})
        missing_name = tools_service.execute_tool_call({
            "id": "call-1",
            "function": {"arguments": "{}"},
        })
        self.assertEqual(
            missing_function["error_code"],
            "missing_function",
        )
        self.assertEqual(missing_name["error_code"], "missing_tool_name")

    def test_arguments_must_be_json_object_string(self):
        not_string = tools_service.execute_tool_call(
            make_call("calc", {"expr": "1+1"})
        )
        bad_json = tools_service.execute_tool_call(
            make_call("calc", "{bad")
        )
        not_object = tools_service.execute_tool_call(
            make_call("calc", "[]")
        )
        self.assertEqual(
            not_string["error_code"],
            "invalid_arguments_type",
        )
        self.assertEqual(bad_json["error_code"], "invalid_arguments_json")
        self.assertEqual(not_object["error_code"], "invalid_arguments")

    def test_unknown_tool(self):
        result = tools_service.execute_tool_call(
            make_call("missing", "{}")
        )
        self.assertEqual(result["error_code"], "unknown_tool")

def test_get_user_profile_success(self):
    fake_memory = {
        "profile": {
            "name": "康",
            "city": "郑州",
            "job": "AI短剧",
        }
    }

    with patch.object(
        tools_service,
        "load_memory",
        return_value=fake_memory,
    ) as load_memory:
        result = tools_service.get_user_profile({}, "u001")

    data = json.loads(result)

    self.assertEqual(data["name"], "康")
    self.assertEqual(data["city"], "郑州")
    self.assertEqual(data["job"], "AI短剧")

    load_memory.assert_called_once_with("u001")

def test_tool_internal_exception_is_controlled(self):
        def explode(_arguments):
            raise RuntimeError("private detail")

        tools_service.TOOLS["explode"] = explode
        try:
            result = tools_service.execute_tool_call(
                make_call("explode", "{}")
            )
        finally:
            tools_service.TOOLS.pop("explode", None)

        self.assertEqual(result["error_code"], "tool_execution_error")
        self.assertNotIn("private detail", result["content"])

def test_fake_web_search_is_not_exposed(self):
        names = {
            schema["function"]["name"]
            for schema in tools_service.TOOL_SCHEMAS
        }
        self.assertEqual(names, {"calc"})
        self.assertNotIn("web_search", tools_service.TOOLS)


if __name__ == "__main__":
    unittest.main()

