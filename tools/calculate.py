"""定义数学计算工具。"""

from __future__ import annotations
import ast
import operator
import time
from typing import Any
from my_react_agent_langchain.logging.logger import get_active_logger
from my_react_agent_langchain.tools.base import BaseAgentTool


class CalculateTool(BaseAgentTool):
    """执行基础数学表达式计算的工具。"""

    name = "calculate"
    description = (
        "用于执行数学表达式计算，适合处理加减乘除、括号和小数。"
        "它尤其适合多步数学问题中的单步计算。"
        "当题目要求分步求解时，应多次调用本工具，而不是一次性跳过中间步骤。"
    )
    input_hint = (
        "传入一个可计算的单步数学表达式字符串，例如：(25 + 15) * 3 - 8。"
        "如果题目要求分步，请每次只传入当前这一步需要计算的表达式。"
    )

    # 只允许基础算术运算，避免把计算工具变成任意代码执行器。
    _ALLOWED_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def run(self, tool_input: str) -> str:
        """接收数学表达式并返回计算结果。"""
        started_at = time.perf_counter()
        logger = get_active_logger()
        expression = tool_input.strip()
        if not expression:
            result = "计算失败：输入不能为空。"
            if logger is not None:
                logger.log_tool_call(
                    tool_name=self.name,
                    tool_input=tool_input,
                    tool_output=result,
                    success=False,
                    duration_ms=(time.perf_counter() - started_at) * 1000,
                )
            return result

        try:
            syntax_tree = ast.parse(expression, mode="eval")
            result = self._evaluate_node(syntax_tree.body)
        except ZeroDivisionError:
            return "计算失败：除数不能为 0。"
        except ValueError as exc:
            return f"计算失败：{exc}"
        except SyntaxError:
            return "计算失败：表达式格式不正确。"
        except Exception as exc:
            final_result = f"计算失败：{exc}"
            if logger is not None:
                logger.log_tool_call(
                    tool_name=self.name,
                    tool_input=tool_input,
                    tool_output=final_result,
                    success=False,
                    duration_ms=(time.perf_counter() - started_at) * 1000,
                )
            return final_result

        final_result = str(result)
        if logger is not None:
            logger.log_tool_call(
                tool_name=self.name,
                tool_input=tool_input,
                tool_output=final_result,
                success=True,
                duration_ms=(time.perf_counter() - started_at) * 1000,
            )
        return final_result

    def _evaluate_node(self, node: ast.AST) -> Any:
        """递归解析 AST，仅执行允许的数学节点。"""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("只支持整数和浮点数。")

        if isinstance(node, ast.Num):  # 兼容旧版本 Python 的数字节点。
            return node.n

        if isinstance(node, ast.BinOp):
            left = self._evaluate_node(node.left)
            right = self._evaluate_node(node.right)
            operator_func = self._ALLOWED_OPERATORS.get(type(node.op))
            if operator_func is None:
                raise ValueError("表达式中包含不支持的二元运算符。")
            return operator_func(left, right)

        if isinstance(node, ast.UnaryOp):
            operand = self._evaluate_node(node.operand)
            operator_func = self._ALLOWED_OPERATORS.get(type(node.op))
            if operator_func is None:
                raise ValueError("表达式中包含不支持的一元运算符。")
            return operator_func(operand)

        raise ValueError("表达式中包含不被允许的内容。")
