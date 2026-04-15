"""封装本地知识库检索工具。
怎么把知识库检索能力交给 agent 使用？
"""

from __future__ import annotations

import time

from my_react_agent_langchain.logging.logger import get_active_logger
from my_react_agent_langchain.rag.retriever import (
    DEFAULT_RETRIEVAL_TOP_K,
    KnowledgeRetriever,
)
from my_react_agent_langchain.tools.base import BaseAgentTool


class RetrieveTool(BaseAgentTool):
    """从本地知识库中检索相关片段的工具。"""

    name = "retrieve"
    description = (
        "用于从本地知识库中检索相关内容。"
        "当用户的问题涉及已导入的项目文档、课程资料、PDF、Word、TXT、JSON 等内部知识时，优先使用该工具。"
        "特别适合回答课程概念、章节定义、原理说明、术语解释、项目介绍、文档结构等问题。"
        "该工具返回的是最相关的知识片段，而不是最终答案。"
    )
    input_hint = (
        "输入一个简洁明确的知识库检索问题或关键词。"
        "适合询问本地文档中的概念定义、原理解释、章节内容、项目介绍、术语解释等。"
        "如果问题是最新新闻或互联网实时信息，请不要使用本工具。"
    )

    def __init__(self, top_k: int = DEFAULT_RETRIEVAL_TOP_K) -> None:
        super().__init__()
        self.top_k = top_k
        self.retriever = KnowledgeRetriever()

    def run(self, tool_input: str) -> str:
        """执行本地知识库检索，并返回带约束的结果文本。"""
        started_at = time.perf_counter()
        logger = get_active_logger()
        normalized_query = tool_input.strip()
        if not normalized_query:
            result = "知识库检索失败：输入不能为空。"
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
            results = self.retriever.retrieve(normalized_query, top_k=self.top_k)
            if logger is not None:
                logger.log_retrieval(
                    query=normalized_query,
                    top_k=self.top_k,
                    results=results,
                    duration_ms=(time.perf_counter() - started_at) * 1000,
                )
            if not results:
                final_result = (
                    f"知识库检索查询：{normalized_query}\n"
                    "未检索到相关知识片段。\n"
                    "回答约束：如果当前知识库结果不足以支持答案，请明确说明无法确定，不要使用知识库之外的信息补充。"
                )
                if logger is not None:
                    logger.log_tool_call(
                        tool_name=self.name,
                        tool_input=tool_input,
                        tool_output=final_result,
                        success=True,
                        duration_ms=(time.perf_counter() - started_at) * 1000,
                    )
                return final_result

            formatted_results = self.retriever.format_results(normalized_query, results)
            final_result = (
                f"{formatted_results}\n"
                "回答约束：\n"
                "1. 只能基于以上知识库片段回答问题。\n"
                "2. 如果以上片段不足以支持某个结论，请明确说明“根据当前知识库内容无法确定”。\n"
                "3. 不要使用知识库片段之外的常识、推测或训练知识补充答案。"
            )
            if logger is not None:
                logger.log_tool_call(
                    tool_name=self.name,
                    tool_input=tool_input,
                    tool_output=final_result,
                    success=True,
                    duration_ms=(time.perf_counter() - started_at) * 1000,
                )
            return final_result
        except Exception as exc:
            final_result = f"知识库检索失败：{exc}"
            if logger is not None:
                logger.log_tool_call(
                    tool_name=self.name,
                    tool_input=tool_input,
                    tool_output=final_result,
                    success=False,
                    duration_ms=(time.perf_counter() - started_at) * 1000,
                )
            return final_result
