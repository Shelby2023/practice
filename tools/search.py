"""定义基于 SerpApi 的搜索工具。"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List

from langchain_community.utilities import SerpAPIWrapper

from my_react_agent_langchain.config import SERPAPI_API_KEY
from my_react_agent_langchain.logging.logger import get_active_logger
from my_react_agent_langchain.tools.base import BaseAgentTool


class SearchTool(BaseAgentTool):
    """执行真实网络搜索并返回整理后的搜索结果。"""

    name = "search"
    description = "用于检索外部事实信息、定义、背景资料和公开网页内容。"
    input_hint = "传入简洁明确的搜索查询，例如：Python 编程语言的发布时间"

    def __init__(self) -> None:
        super().__init__()
        # 优先读取项目配置文件，其次回退到环境变量。
        self.api_key = SERPAPI_API_KEY.strip() or os.getenv(
            "SERPAPI_API_KEY", ""
        ).strip()
        self.search_client = None

        if self.api_key:
            self.search_client = SerpAPIWrapper(
                serpapi_api_key=self.api_key,
                params={
                    "engine": "google",
                    "hl": "zh-cn",
                    "gl": "cn",
                },
            )

    def run(self, tool_input: str) -> str:
        """接收搜索查询并返回格式化后的搜索结果。"""
        started_at = time.perf_counter()
        logger = get_active_logger()
        query = tool_input.strip()
        if not query:
            result = "搜索失败：查询内容不能为空。"
            if logger is not None:
                logger.log_tool_call(
                    tool_name=self.name,
                    tool_input=tool_input,
                    tool_output=result,
                    success=False,
                    duration_ms=(time.perf_counter() - started_at) * 1000,
                )
            return result

        if self.search_client is None:
            result = "搜索失败：未配置 SERPAPI_API_KEY，无法执行联网搜索。"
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
            result = self.search_client.results(query)
        except Exception as exc:
            error_result = f"搜索失败：{exc}"
            if logger is not None:
                logger.log_tool_call(
                    tool_name=self.name,
                    tool_input=tool_input,
                    tool_output=error_result,
                    success=False,
                    duration_ms=(time.perf_counter() - started_at) * 1000,
                )
            return error_result

        organic_results = result.get("organic_results", [])
        answer_box = result.get("answer_box", {})

        formatted_lines: List[str] = [
            f"搜索查询：{query}",
            "以下是最相关的前三条检索结果，请仅基于这些结果回答问题。",
        ]

        direct_answer = self._extract_direct_answer(answer_box)
        if direct_answer:
            formatted_lines.append(f"直接答案：{direct_answer}")

        if organic_results:
            formatted_lines.append("最相关的前三条检索结果：")
            for index, item in enumerate(organic_results[:3], start=1):
                formatted_lines.extend(self._format_organic_result(index, item))
        else:
            formatted_lines.append("最相关的前三条检索结果：未找到相关结果。")

        formatted_lines.extend(
            [
                "回答约束：",
                "1. 只能使用以上前三条检索结果中的信息作答。",
                "2. 如果以上结果无法支持某个结论，请明确说明“根据当前检索结果无法确定”。",
                "3. 不要使用检索结果之外的常识、推测或训练知识补充答案。",
            ]
        )

        final_result = "\n".join(formatted_lines)
        if logger is not None:
            logger.log_tool_call(
                tool_name=self.name,
                tool_input=tool_input,
                tool_output=final_result,
                success=True,
                duration_ms=(time.perf_counter() - started_at) * 1000,
            )
        return final_result

    def _extract_direct_answer(self, answer_box: Dict[str, Any]) -> str:
        """从 answer_box 中提取直接答案。"""
        for key in ("answer", "snippet", "title"):
            value = answer_box.get(key)
            if value:
                return str(value)
        return ""

    def _format_organic_result(
        self, index: int, item: Dict[str, Any]
    ) -> List[str]:
        """将单条自然搜索结果格式化为多行文本。"""
        title = item.get("title", "无标题")
        link = item.get("link", "无链接")
        snippet = item.get("snippet", "无摘要")
        source = item.get("source", "未知来源")

        return [
            f"{index}. 标题：{title}",
            f"   来源：{source}",
            f"   链接：{link}",
            f"   摘要：{snippet}",
        ]
