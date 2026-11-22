import ast
import json
import requests
import logging
import operator
import re
from typing import Any, Callable
from memory_service import load_memory

logger = logging.getLogger(__name__)
TOOLS: dict[str, Callable[[dict[str, Any]], str]] = {}
TOOL_SCHEMAS: list[dict[str, Any]] = []
MAX_EXPRESSION_LENGTH = 100
MAX_PARENTHESES_DEPTH = 10
MAX_AST_NODES = 80
MAX_ABS_RESULT = 1e100
BIN_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
SEARCH_API_URL = 1

class ToolInputError(ValueError):
    """工具参数不符合要求。"""


def tool(
    name: str,
    description: str,
    parameters: dict[str, Any],
) -> Callable:
    def wrap(func: Callable[[dict[str, Any]], str]) -> Callable:
        TOOLS[name] = func
        TOOL_SCHEMAS.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        })
        return func

    return wrap


def _validate_parentheses(expr: str) -> None:
    depth = 0
    for char in expr:
        if char == "(":
            depth += 1
            if depth > MAX_PARENTHESES_DEPTH:
                raise ToolInputError("括号嵌套过深")
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ToolInputError("括号不匹配")

    if depth != 0:
        raise ToolInputError("括号不匹配")


def _check_number(value: Any) -> int | float:
    if type(value) not in (int, float):
        raise ToolInputError("计算表达式只允许数字")
    if abs(value) > MAX_ABS_RESULT:
        raise ToolInputError("计算结果过大")
    return value


def _calculate_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _calculate_node(node.body)
    if isinstance(node, ast.Constant):
        return _check_number(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPERATORS:
        left = _calculate_node(node.left)
        right = _calculate_node(node.right)
        try:
            value = BIN_OPERATORS[type(node.op)](left, right)
        except ZeroDivisionError as error:
            raise ToolInputError("不能除以零") from error
        return _check_number(value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        value = UNARY_OPERATORS[type(node.op)](_calculate_node(node.operand))
        return _check_number(value)
    raise ToolInputError("计算表达式包含不支持的语法")


def _safe_calculate(expr: str) -> int | float:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as error:
        raise ToolInputError("计算表达式格式错误") from error
    if sum(1 for _node in ast.walk(tree)) > MAX_AST_NODES:
        raise ToolInputError("计算表达式过于复杂")
    return _calculate_node(tree)


@tool(
    "calc",
    "计算只包含数字、加减乘除、小数和括号的表达式。",
    {
        "type": "object",
        "properties": {
            "expr": {
                "type": "string",
                "description": "数学表达式，例如 (99+1)*2",
                "maxLength": MAX_EXPRESSION_LENGTH,
            }
        },
        "required": ["expr"],
        "additionalProperties": False,
    },
)
def calc(args: dict[str, Any]) -> str:
    expr = args.get("expr", "")
    if not isinstance(expr, str) or not expr.strip():
        raise ToolInputError("计算表达式不能为空")

    expr = expr.strip()
    if len(expr) > MAX_EXPRESSION_LENGTH:
        raise ToolInputError("计算表达式不能超过 100 个字符")
    if "**" in expr:
        raise ToolInputError("不支持指数运算")
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expr):
        raise ToolInputError("计算表达式包含非法字符")

    compact_expr = expr.replace(" ", "")
    if re.search(r"[+\-*/]{2,}", compact_expr):
        raise ToolInputError("计算表达式包含连续运算符")
    _validate_parentheses(compact_expr)

    return str(_safe_calculate(compact_expr))

@tool(
    name="web_search",
    description="联网搜索功能尚未接入，当前不可用，请勿调用。",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "要搜索的关键词或问题。"
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)
def web_search(args: dict[str, Any]) -> str:
    query = args.get("query", "")

    if not isinstance(query, str) or not query.strip():
        raise ToolInputError("query 必须是非空字符串")

    query = query.strip()

    try:
        response = requests.get(
            SEARCH_API_URL,
            params={"q": query},
            timeout=10,
        )
        response.raise_for_status()
        logger.info("搜索响应状态码: %s", response.status_code)
    except requests.Timeout as error:
        raise ToolInputError("搜索请求超时") from error

    except requests.RequestException as error:
        raise ToolInputError("搜索服务请求失败") from error

    data = response.json()

    return json.dumps(data, ensure_ascii=False)

@tool(
    name="get_user_profile",
    description="查询当前用户已保存的个人资料。",
    parameters={
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    },
)
def get_user_profile(
    args: dict[str, Any],
    user_id: str,
) -> str:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ToolInputError("user_id 必须是非空字符串")

    user_id = user_id.strip()

    memory = load_memory(user_id)
    profile = memory.get("profile", {})

    return json.dumps(profile, ensure_ascii=False)


            

def _tool_error(
    call_id: str,
    name: str,
    code: str,
    content: str,
) -> dict[str, Any]:
    logger.warning(
        "工具执行失败: tool=%s, error_code=%s",
        name or "unknown",
        code,
    )
    return {
        "ok": False,
        "tool_call_id": call_id,
        "tool_name": name,
        "error_code": code,
        "content": content,
    }



def execute_tool_call(
    tool_call: Any,
    user_id: str,
) -> dict[str, Any]:
    if not isinstance(tool_call, dict):
        return _tool_error(
            "", "", "invalid_tool_call",
            "工具调用格式无效"
        )

    call_id = tool_call.get("id")
    if not isinstance(call_id, str) or not call_id:
        return _tool_error(
            "", "", "missing_tool_call_id",
            "工具调用缺少 id"
        )

    function = tool_call.get("function")
    if not isinstance(function, dict):
        return _tool_error(
            call_id, "", "missing_function",
            "工具调用缺少 function"
        )

    name = function.get("name")
    if not isinstance(name, str) or not name:
        return _tool_error(
            call_id, "", "missing_tool_name",
            "工具调用缺少 name"
        )

    raw_arguments = function.get("arguments")
    if not isinstance(raw_arguments, str):
        return _tool_error(
            call_id, name,
            "invalid_arguments_type",
            "工具参数必须是 JSON 字符串"
        )

    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return _tool_error(
            call_id, name,
            "invalid_arguments_json",
            "工具参数不是合法 JSON"
        )

    if not isinstance(arguments, dict):
        return _tool_error(
            call_id, name,
            "invalid_arguments",
            "工具参数解析后必须是对象"
        )

    tool_func = TOOLS.get(name)
    if tool_func is None:
        return _tool_error(
            call_id, name,
            "unknown_tool",
            "请求的工具不存在"
        )

    try:
        if name == "get_user_profile":
            content = tool_func(arguments, user_id)
        else:
            content = tool_func(arguments)
    except ToolInputError as error:
        return _tool_error(
            call_id, name,
            "invalid_arguments",
            str(error)
        )
    except Exception as error:
        logger.error(
            "工具内部异常: tool=%s, error_type=%s",
            name,
            type(error).__name__,
        )
        return _tool_error(
            call_id, name,
            "tool_execution_error",
            "工具执行失败"
        )

    logger.info("工具执行成功: tool=%s", name)
    return {
        "ok": True,
        "tool_call_id": call_id,
        "tool_name": name,
        "content": str(content),
    }
