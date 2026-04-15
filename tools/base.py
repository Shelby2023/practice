"""定义项目中所有工具共享的抽象能力。"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Optional
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


class ToolInputSchema(BaseModel):
    """默认的单字符串工具输入结构。"""

    tool_input: str = Field(..., description="The input string passed to the tool.")


class BaseAgentTool(ABC):
    """统一项目工具对外暴露方式的基类。"""

    name: str
    description: str
    input_hint: str  # 输入提示：告诉模型这个工具期望接收什么样的输入。
    args_schema: type[BaseModel] = ToolInputSchema # 输入结构

    def __init__(self) -> None:
        # 在初始化阶段尽早校验工具元信息，避免运行时才暴露配置问题。
        if not getattr(self, "name", None):
            raise ValueError("工具必须定义非空的 `name`。")
        if not getattr(self, "description", None):
            raise ValueError("工具必须定义非空的 `description`。")
        if not getattr(self, "input_hint", None):
            raise ValueError("工具必须定义非空的 `input_hint`。")

    @abstractmethod
    def run(self, tool_input: str) -> str:
        """执行具体工具逻辑，并返回字符串结果。"""

    def get_full_description(self) -> str:
        """组合工具用途和输入说明，供模型理解何时以及如何使用工具。"""
        return f"{self.description} 输入格式：{self.input_hint}"

    def _invoke(self, tool_input: str) -> str:
        """为 LangChain 调用提供统一包装层。"""
        return self.run(tool_input)

    def to_langchain_tool(self) -> StructuredTool:
        """将项目内工具转换为 LangChain 可用的 StructuredTool。"""
        return StructuredTool.from_function(
            func=self._invoke,
            name=self.name,
            description=self.get_full_description(),
            args_schema=self.args_schema,
        )

    def to_dict(self) -> dict[str, Any]:
        """返回工具元信息，便于调试或注册器查看。"""
        return {
            "name": self.name,
            "description": self.description,
            "input_hint": self.input_hint,
            "args_schema": self.args_schema.__name__
            if self.args_schema is not None
            else None,
        }

    @classmethod
    def build_input_schema(
        cls, field_name: str = "tool_input", description: Optional[str] = None
    ) -> type[BaseModel]:
        """为单字符串输入工具动态构建一个简单的输入结构。"""
        field_description = description or "传递给工具的输入字符串。"
        return type(
            f"{cls.__name__}InputSchema",
            (BaseModel,),
            {
                "__annotations__": {field_name: str},
                field_name: Field(..., description=field_description),
            },
        )
