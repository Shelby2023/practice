"""定义日志模块中使用的核心数据结构。

这个文件只负责回答一件事：
“一次 agent 运行，需要记录哪些日志信息？”

当前按最小但完整的日志设计，定义 5 类核心对象：
1. AgentRunLog：一次完整运行的总日志
2. ToolCallLog：一次工具调用日志
3. RetrievalItemLog：一条检索结果日志
4. RetrievalLog：一次完整检索行为日志
5. ErrorLog：一次错误日志
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ErrorLog:
    """记录一次错误或异常信息。"""

    error_type: str
    message: str
    stage: str
    details: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """导出为普通字典，便于后续写入 JSON 日志。"""
        return asdict(self)


@dataclass
class ToolCallLog:
    """记录一次具体的工具调用。"""

    tool_name: str
    tool_input: Any
    tool_output: Optional[str] = None
    success: bool = True
    error: Optional[ErrorLog] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """导出为普通字典。"""
        data = asdict(self)
        if self.error is not None:
            data["error"] = self.error.to_dict()
        return data


@dataclass
class RetrievalItemLog:
    """记录一条单独的知识库检索结果。"""

    content: str
    score: Optional[float] = None
    file_name: str = ""
    source_path: str = ""
    heading: str = ""
    chunk_index: Any = ""
    doc_type: str = ""
    document_md5: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """导出为普通字典。"""
        return asdict(self)


@dataclass
class RetrievalLog:
    """记录一次完整的本地知识库检索行为。"""

    query: str
    top_k: int
    result_count: int = 0
    results: List[RetrievalItemLog] = field(default_factory=list)
    duration_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """导出为普通字典。"""
        return {
            "query": self.query,
            "top_k": self.top_k,
            "result_count": self.result_count,
            "results": [item.to_dict() for item in self.results],
            "duration_ms": self.duration_ms,
        }


@dataclass
class AgentRunLog:
    """记录一次完整的 agent 运行。

    这是最外层的总日志对象，其他日志对象都会挂在这里。
    """

    run_id: str
    session_id: Optional[str] = None
    timestamp: Optional[str] = None
    user_input: str = ""
    routed_input: str = ""
    route_hint: str = ""
    model_name: str = ""
    available_tools: List[str] = field(default_factory=list)
    tool_calls: List[ToolCallLog] = field(default_factory=list)
    retrievals: List[RetrievalLog] = field(default_factory=list)
    final_answer: str = ""
    status: str = "success"
    error: Optional[ErrorLog] = None
    duration_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """导出为普通字典，便于后续统一落盘。"""
        return {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "user_input": self.user_input,
            "routed_input": self.routed_input,
            "route_hint": self.route_hint,
            "model_name": self.model_name,
            "available_tools": self.available_tools,
            "tool_calls": [tool_call.to_dict() for tool_call in self.tool_calls],
            "retrievals": [retrieval.to_dict() for retrieval in self.retrievals],
            "final_answer": self.final_answer,
            "status": self.status,
            "error": self.error.to_dict() if self.error else None,
            "duration_ms": self.duration_ms,
        }
