"""统一管理项目中的工具实例。"""

from __future__ import annotations
from typing import List
from langchain_core.tools import StructuredTool
from my_react_agent_langchain.tools.base import BaseAgentTool
from my_react_agent_langchain.tools.browser_fill_form import BrowserFillFormTool
from my_react_agent_langchain.tools.calculate import CalculateTool
from my_react_agent_langchain.tools.retrieve import RetrieveTool
from my_react_agent_langchain.tools.search import SearchTool


class ToolRegistry:
    """负责收集项目工具并对外提供统一访问入口。"""

    def __init__(self) -> None:
        self._tools: List[BaseAgentTool] = [
            CalculateTool(),
            BrowserFillFormTool(),
            RetrieveTool(),
            SearchTool(),
        ]

    def get_tools(self) -> List[BaseAgentTool]:
        """返回项目内部定义的工具实例列表。"""
        return self._tools

    def get_langchain_tools(self) -> List[StructuredTool]:
        """返回可直接交给 LangChain agent 使用的工具列表。"""
        return [tool.to_langchain_tool() for tool in self._tools]

    def get_tool_metadata(self) -> List[dict]:
        """返回所有工具的元信息，便于调试和查看。"""
        return [tool.to_dict() for tool in self._tools]
