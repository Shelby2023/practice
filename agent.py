"""定义基于 LangChain 1.x 的 ReAct 风格 Agent 封装。"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List

from langchain.agents import create_agent
from langchain_ollama.chat_models import ChatOllama

from my_react_agent_langchain.config import (
    AGENT_MAX_ITERATIONS,
    AGENT_VERBOSE,
    LLM_BASE_URL,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    LLM_TIMEOUT,
)
from my_react_agent_langchain.logging.logger import AgentLogger
from my_react_agent_langchain.logging.logger import set_active_logger
from my_react_agent_langchain.prompts import MY_REACT_PROMPT
from my_react_agent_langchain.tools.registry import ToolRegistry


class MyReActAgent:
    """对 LangChain 1.x agent 的项目内封装。

    当前支持四类核心工具：
    - `calculate`：数学计算与多步数量推理中的单步计算
    - `browser_fill_form`：固定网页打开、表单填写、按钮点击与页面提交
    - `retrieve`：本地知识库检索，面向已导入的 PDF / Word / TXT / JSON 等文档
    - `search`：互联网公开信息搜索，面向最新事实和外部资料
    """

    def __init__(self, name: str = "我的推理行动助手") -> None:
        self.name = name
        self.history: List[Dict[str, Any]] = []
        self.logger = AgentLogger()
        self.local_knowledge_keywords = [
            "happy-llm",
            "nlp",
            "自然语言处理",
            "transformer",
            "注意力机制",
            "attention",
            "预训练语言模型",
            "大语言模型",
            "llm",
            "rag",
            "agent",
            "lora",
            "qlora",
            "tokenizer",
            "encoder",
            "decoder",
            "query",
            "key",
            "value",
        ]
        self.internet_bias_keywords = [
            "最新",
            "今天",
            "今年",
            "最近",
            "新闻",
            "发布会",
            "价格",
            "销量",
            "股价",
            "官网最新",
            "实时",
            "2025",
            "2026",
        ]
        self.browser_target_keywords = [
            "网址",
            "网页",
            "打开网址",
            "页面",
            "网站",
            "表单",
            "输入框",
            "按钮",
            "固定网址",
            "复选框",
            "checkbox",
        ]
        self.browser_action_keywords = [
            "打开",
            "访问",
            "进入",
            "填写",
            "填入",
            "输入",
            "勾选",
            "选择",
            "点击",
            "提交",
            "保存",
            "上传",
            "自动填写",
            "自动操作",
        ]

        # 初始化 ChatOllama 模型，统一从配置文件中读取参数。
        self.llm = ChatOllama(
            model=LLM_MODEL_NAME,
            base_url=LLM_BASE_URL,
            temperature=LLM_TEMPERATURE,
            timeout=LLM_TIMEOUT,
        )

        # 初始化工具注册器，并取出 LangChain 可直接使用的工具列表。
        self.tool_registry = ToolRegistry()
        self.tools = self.tool_registry.get_langchain_tools()
        self.available_tool_names = [tool.name for tool in self.tools]

        # LangChain 1.x 通过 create_agent 创建 graph-based agent，
        # system_prompt 只需要提供系统级行为约束，不再使用旧版 PromptTemplate。
        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=MY_REACT_PROMPT,
            # 关闭 LangChain 原始调试输出，改为使用项目内更易读的结构化日志。
            debug=False,
            name=self.name,
        )

    def run(self, input_text: str) -> str:
        """执行一次用户问题，并返回最终答案。"""
        started_at = time.perf_counter()
        route_hint = self._build_route_hint(input_text)
        routed_input = self._build_routed_input(input_text)

        # 每次运行开始时创建一条新的结构化日志。
        self.logger.start_run(
            user_input=input_text,
            model_name=LLM_MODEL_NAME,
            available_tools=self.available_tool_names,
        )
        set_active_logger(self.logger)
        self.logger.set_route_info(
            routed_input=routed_input,
            route_hint=route_hint,
        )

        try:
            # 使用 values 模式流式返回完整状态，这样每个 chunk 都包含当前 messages。
            final_result: Dict[str, Any] = {}
            printed_message_count = 0
            for chunk in self.agent.stream(
                {"messages": [{"role": "user", "content": routed_input}]},
                config={"recursion_limit": AGENT_MAX_ITERATIONS * 2 + 1},
                stream_mode="values",
            ):
                final_result = chunk
                if AGENT_VERBOSE:
                    messages = chunk.get("messages", [])
                    printed_message_count = self._print_new_messages(
                        messages, printed_message_count
                    )

            messages = final_result.get("messages", [])
            output_text = self._extract_text_from_messages(messages)
            duration_ms = (time.perf_counter() - started_at) * 1000

            self.logger.set_final_answer(
                final_answer=output_text,
                duration_ms=duration_ms,
                status="success",
            )
            self.logger.finish_run(duration_ms=duration_ms)
            log_file = self.logger.save_to_jsonl()

            self.history.append(
                {
                    "input": input_text,
                    "output": output_text,
                    "messages": messages,
                    "log": self.logger.to_dict(),
                    "log_file": str(log_file) if log_file is not None else "",
                }
            )

            set_active_logger(None)
            return output_text
        except Exception as exc:
            duration_ms = (time.perf_counter() - started_at) * 1000
            self.logger.log_error(
                error_type=type(exc).__name__,
                message=str(exc),
                stage="generation",
                details={"input": input_text},
            )
            self.logger.finish_run(duration_ms=duration_ms)
            self.logger.save_to_jsonl()
            set_active_logger(None)
            raise

    def _build_routed_input(self, input_text: str) -> str:
        """在不改变用户原问题的前提下，增加一层轻量路由提示。

        目的不是强行替代模型决策，而是在“本地课程/文档概念”和“互联网公开信息”
        同时都可能适用时，给模型一个更稳定的优先级提示。
        """
        route_hint = self._build_route_hint(input_text)
        if not route_hint:
            return input_text
        return f"{route_hint}\n\n用户问题：{input_text}"

    def _build_route_hint(self, input_text: str) -> str:
        """根据问题内容生成工具优先级提示。"""
        normalized_text = input_text.strip().lower()
        if not normalized_text:
            return ""

        # 明确要求基于本地知识库回答时，优先走 retrieve。
        if "本地知识库" in input_text or "根据知识库" in input_text or "根据本地文档" in input_text:
            return (
                "路由提示：这个问题明确要求基于本地知识库或本地文档回答。"
                "请优先使用 retrieve，不要优先使用 search。"
            )

        has_browser_target_signal = any(keyword in input_text for keyword in self.browser_target_keywords)
        has_browser_action_signal = any(keyword in input_text for keyword in self.browser_action_keywords)
        has_browser_signal = has_browser_target_signal and has_browser_action_signal
        has_local_signal = any(keyword in normalized_text for keyword in self.local_knowledge_keywords)
        has_internet_signal = any(keyword in normalized_text for keyword in self.internet_bias_keywords)

        # 明确是网页交互任务时，优先走 browser_fill_form，而不是 search。
        if has_browser_signal and not has_internet_signal and not has_local_signal:
            return (
                "路由提示：这个问题更像是在要求打开固定网页、填写页面字段、点击按钮或提交表单。"
                "请优先使用 browser_fill_form，不要把它当作普通信息检索问题交给 search。"
            )

        if has_browser_signal and has_internet_signal and not has_local_signal:
            return (
                "路由提示：这个问题同时带有网页相关词和外部信息词。"
                "如果核心目标是打开网页并执行交互操作，请优先使用 browser_fill_form；"
                "只有在任务本质是查询公开信息而不是操作页面时，才优先使用 search。"
            )

        if has_browser_signal and has_local_signal:
            return (
                "路由提示：这个问题同时带有本地知识库语义和网页操作语义。"
                "如果用户是在要求操作固定网页或填写表单，请优先使用 browser_fill_form；"
                "如果用户是在询问本地文档中的概念、原理或项目内容，请优先使用 retrieve。"
            )

        if has_local_signal and not has_internet_signal:
            return (
                "路由提示：这个问题更像是在询问本地课程资料、项目文档或知识库中的概念与原理。"
                "请优先使用 retrieve；只有在知识库无法支持答案时，再考虑 search。"
            )

        if has_internet_signal and not has_local_signal:
            return (
                "路由提示：这个问题更像是在询问互联网公开信息或最新事实。"
                "请优先使用 search。"
            )

        if has_local_signal and has_internet_signal:
            return (
                "路由提示：这个问题同时可能涉及本地知识库和互联网信息。"
                "如果问题是在解释课程概念、章节原理或项目文档内容，请优先使用 retrieve；"
                "如果问题是在查询最新事实、实时数据或外部公开信息，请优先使用 search。"
            )

        return ""

    def get_history(self) -> List[Dict[str, Any]]:
        """返回当前 agent 的执行历史。"""
        return self.history

    def clear_history(self) -> None:
        """清空历史记录，便于重新测试。"""
        self.history.clear()

    def _extract_text_from_messages(self, messages: List[Any]) -> str:
        """从 LangChain 返回的消息列表中提取最后一条助手文本。"""
        for message in reversed(messages):
            message_type = getattr(message, "type", "")
            if message_type not in {"ai", "assistant"}:
                continue

            content = getattr(message, "content", "")
            if isinstance(content, str):
                return content

            if isinstance(content, list):
                text_parts: List[str] = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                return "\n".join(part for part in text_parts if part).strip()

        return ""

    def _print_new_messages(self, messages: List[Any], start_index: int) -> int:
        """按消息类型打印本轮新增消息，避免直接输出原始 chunk 字典。"""
        for index in range(start_index, len(messages)):
            message = messages[index]
            self._print_message(message)
        return len(messages)

    def _print_message(self, message: Any) -> None:
        """将不同类型的消息格式化为更易读的日志。"""
        message_type = getattr(message, "type", "unknown")

        if message_type == "human":
            print(f"[用户] {self._extract_message_text(message)}")
            return

        if message_type == "tool":
            tool_name = getattr(message, "name", "unknown_tool")
            print(f"[观察] {tool_name} -> {self._extract_message_text(message)}")
            return

        if message_type in {"ai", "assistant"}:
            tool_calls = getattr(message, "tool_calls", []) or []
            if tool_calls:
                thought = self._build_tool_call_thought(tool_calls)
                if thought:
                    print(f"[思考] {thought}")
                for tool_call in tool_calls:
                    tool_name = tool_call.get("name", "unknown_tool")
                    tool_args = tool_call.get("args", {})
                    print(f"[行动] {tool_name} -> 参数: {tool_args}")

            content = self._extract_message_text(message)
            if content:
                print(f"[思考] 我已经获得足够信息，可以给出最终答案。")
                print(f"[最终答案] {content}")
            return

        print(f"[{message_type}] {self._extract_message_text(message)}")

    def _build_tool_call_thought(self, tool_calls: List[Dict[str, Any]]) -> str:
        """根据工具调用信息生成一条简洁的思考说明。"""
        if not tool_calls:
            return ""

        if len(tool_calls) > 1:
            tool_names = [tool_call.get("name", "unknown_tool") for tool_call in tool_calls]
            return (
                "这个问题需要结合多个工具继续处理，"
                f"我将按顺序调用：{', '.join(tool_names)}。"
            )

        first_call = tool_calls[0]
        tool_name = first_call.get("name", "")

        if tool_name == "calculate":
            return "这个问题需要进行数学计算，我先调用 calculate 工具。"

        if tool_name == "retrieve":
            return "这个问题涉及本地知识库中的文档内容，我先调用 retrieve 工具。"

        if tool_name == "search":
            return "这个问题需要查询外部事实信息，我先调用 search 工具。"

        if tool_name == "browser_fill_form":
            return "这个问题需要执行网页交互或表单填写，我先调用 browser_fill_form 工具。"

        return f"这个问题需要借助工具继续处理，我先调用 {tool_name}。"

    def _extract_message_text(self, message: Any) -> str:
        """从单条消息对象中提取可读文本。"""
        content = getattr(message, "content", "")
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            text_parts: List[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
            return "\n".join(part for part in text_parts if part).strip()

        return str(content)
