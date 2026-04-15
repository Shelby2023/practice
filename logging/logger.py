"""定义日志管理器，用于记录一次完整的 agent 运行过程。"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from my_react_agent_langchain.config import AGENT_LOG_FILE
from my_react_agent_langchain.logging.models import (
    AgentRunLog,
    ErrorLog,
    RetrievalItemLog,
    RetrievalLog,
    ToolCallLog,
)

_ACTIVE_LOGGER: Optional["AgentLogger"] = None


class AgentLogger:
    """负责收集和管理一次 agent 运行中的日志信息。"""

    def __init__(self, log_file: str = AGENT_LOG_FILE) -> None:
        self.current_run: Optional[AgentRunLog] = None
        self.log_file = Path(log_file)

    def start_run(
        self,
        user_input: str,
        model_name: str,
        available_tools: List[str],
        session_id: Optional[str] = None,
    ) -> AgentRunLog:
        """开始一次新的 agent 运行，并初始化总日志对象。"""
        run_id = str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc).isoformat()

        self.current_run = AgentRunLog(
            run_id=run_id,
            session_id=session_id,
            timestamp=timestamp,
            user_input=user_input,
            model_name=model_name,
            available_tools=available_tools,
            status="running",
        )
        return self.current_run

    def set_route_info(self, routed_input: str, route_hint: str) -> None:
        """记录本次问题在进入模型前的路由信息。"""
        if self.current_run is None:
            return

        self.current_run.routed_input = routed_input
        self.current_run.route_hint = route_hint

    def log_tool_call(
        self,
        tool_name: str,
        tool_input: Any,
        tool_output: Optional[str] = None,
        success: bool = True,
        started_at: Optional[str] = None,
        finished_at: Optional[str] = None,
        duration_ms: Optional[float] = None,
        error: Optional[ErrorLog] = None,
    ) -> ToolCallLog:
        """记录一次工具调用。"""
        tool_log = ToolCallLog(
            tool_name=tool_name,
            tool_input=tool_input,
            tool_output=tool_output,
            success=success,
            started_at=started_at,
            finished_at=finished_at,
            duration_ms=duration_ms,
            error=error,
        )

        if self.current_run is not None:
            self.current_run.tool_calls.append(tool_log)

        return tool_log

    def log_retrieval(
        self,
        query: str,
        top_k: int,
        results: List[Dict[str, Any]],
        duration_ms: Optional[float] = None,
    ) -> RetrievalLog:
        """记录一次知识库检索行为。"""
        retrieval_items = [
            RetrievalItemLog(
                content=item.get("content", ""),
                score=item.get("score"),
                file_name=item.get("file_name", ""),
                source_path=item.get("source_path", ""),
                heading=item.get("heading", ""),
                chunk_index=item.get("chunk_index", ""),
                doc_type=item.get("doc_type", ""),
                document_md5=item.get("document_md5", ""),
            )
            for item in results
        ]

        retrieval_log = RetrievalLog(
            query=query,
            top_k=top_k,
            result_count=len(retrieval_items),
            results=retrieval_items,
            duration_ms=duration_ms,
        )

        if self.current_run is not None:
            self.current_run.retrievals.append(retrieval_log)

        return retrieval_log

    def set_final_answer(
        self,
        final_answer: str,
        duration_ms: Optional[float] = None,
        status: str = "success",
    ) -> None:
        """记录最终答案与整体运行状态。"""
        if self.current_run is None:
            return

        self.current_run.final_answer = final_answer
        self.current_run.duration_ms = duration_ms
        self.current_run.status = status

    def log_error(
        self,
        error_type: str,
        message: str,
        stage: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> ErrorLog:
        """记录一次错误，并挂到当前运行日志上。"""
        error_log = ErrorLog(
            error_type=error_type,
            message=message,
            stage=stage,
            details=details,
        )

        if self.current_run is not None:
            self.current_run.error = error_log
            self.current_run.status = "failed"

        return error_log

    def finish_run(self, duration_ms: Optional[float] = None) -> None:
        """结束当前运行。"""
        if self.current_run is None:
            return

        if self.current_run.status == "running":
            self.current_run.status = "success"

        if duration_ms is not None:
            self.current_run.duration_ms = duration_ms

    def to_dict(self) -> Dict[str, Any]:
        """导出当前运行日志为字典。"""
        if self.current_run is None:
            return {}
        return self.current_run.to_dict()

    def to_json(self, ensure_ascii: bool = False, indent: int = 2) -> str:
        """导出当前运行日志为 JSON 字符串。"""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=ensure_ascii,
            indent=indent,
        )

    def save_to_jsonl(self) -> Optional[Path]:
        """将当前运行日志追加写入本地 jsonl 文件。"""
        if self.current_run is None:
            return None

        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        with self.log_file.open("a", encoding="utf-8") as file:
            file.write(self.to_json(ensure_ascii=False, indent=None))
            file.write("\n")

        return self.log_file


def set_active_logger(logger: Optional[AgentLogger]) -> None:
    """设置当前线程上下文中正在使用的 logger。"""
    global _ACTIVE_LOGGER
    _ACTIVE_LOGGER = logger


def get_active_logger() -> Optional[AgentLogger]:
    """获取当前激活的 logger。"""
    return _ACTIVE_LOGGER
