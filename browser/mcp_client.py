"""Chrome DevTools MCP 的 Python 适配层。

这个文件的职责不是让 agent 直接理解 MCP 协议，
而是把 Chrome DevTools MCP server 封装成一组更稳定、可读的 Python 方法。

当前提供 12 个公开方法：
1. connect()
2. navigate(url)
3. wait_for(...)
4. snapshot()
5. fill(uid, value)
6. fill_form(elements)
7. click(uid)
8. press_key(key)
9. type_text(text, submit_key=None)
10. screenshot(file_path=None)
11. get_current_url()
12. close()

设计原则：
- 对上层工具隐藏 MCP 协议细节
- 尽量保持返回结构统一
- 使用持久会话，避免每个动作都重新启动 MCP server
- 对参数不稳定的 MCP 工具，优先使用保守、可降级的封装方式
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from anyio.from_thread import start_blocking_portal
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class ChromeDevToolsMCPClient:
    """Chrome DevTools MCP 的同步适配客户端。"""

    def __init__(
        self,
        command: str = "npx",
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        browser_url: Optional[str] = None,
        auto_connect: bool = False,
    ) -> None:
        # 默认直接启动官方 Chrome DevTools MCP server。
        self.command = command
        self.args = args or ["-y", "chrome-devtools-mcp@latest"]
        self.env = env or {}
        self.cwd = cwd
        self.browser_url = browser_url
        self.auto_connect = auto_connect

        self._portal_cm = None
        self._portal = None
        self._stdio_cm = None
        self._stdio_wrapper = None
        self._session: Optional[ClientSession] = None
        self._session_wrapper = None
        self._tools_cache: Optional[List[Dict[str, Any]]] = None
        self._initialized = False

    # -------------------------------------------------------------------------
    # 连接与基础调用
    # -------------------------------------------------------------------------
    def connect(self) -> Dict[str, Any]:
        """建立或确认与 Chrome DevTools MCP server 的连接。"""
        if self._initialized and self._session is not None:
            return {
                "success": True,
                "action": "connect",
                "message": "Chrome DevTools MCP 已连接。",
                "data": {
                    "tool_count": len(self._tools_cache or []),
                    "tools": [tool.get("name", "") for tool in self._tools_cache or []],
                },
            }

        server_params = self._build_server_parameters()
        self._portal_cm = start_blocking_portal()
        self._portal = self._portal_cm.__enter__()

        try:
            self._stdio_cm = stdio_client(server_params)
            self._stdio_wrapper = self._portal.wrap_async_context_manager(self._stdio_cm)
            read_stream, write_stream = self._stdio_wrapper.__enter__()

            self._session = ClientSession(read_stream, write_stream)
            self._session_wrapper = self._portal.wrap_async_context_manager(self._session)
            self._session_wrapper.__enter__()
            init_result = self._portal.call(self._session.initialize)
            tool_result = self._portal.call(self._session.list_tools)

            self._tools_cache = [
                tool.model_dump() if hasattr(tool, "model_dump") else dict(tool)
                for tool in getattr(tool_result, "tools", []) or []
            ]
            self._initialized = True

            return {
                "success": True,
                "action": "connect",
                "message": "Chrome DevTools MCP 连接成功。",
                "data": {
                    "server": init_result.model_dump() if hasattr(init_result, "model_dump") else str(init_result),
                    "tool_count": len(self._tools_cache),
                    "tools": [tool.get("name", "") for tool in self._tools_cache],
                },
            }
        except Exception as exc:
            self.close()
            return self._failure_result("connect", f"连接失败：{exc}")

    def close(self) -> Dict[str, Any]:
        """关闭 MCP 会话并清理资源。"""
        errors: List[str] = []

        try:
            if self._session_wrapper is not None:
                self._session_wrapper.__exit__(None, None, None)
        except Exception as exc:
            errors.append(f"关闭 session 失败：{exc}")

        try:
            if self._stdio_wrapper is not None:
                self._stdio_wrapper.__exit__(None, None, None)
        except Exception as exc:
            errors.append(f"关闭 stdio client 失败：{exc}")

        try:
            if self._portal_cm is not None:
                self._portal_cm.__exit__(None, None, None)
        except Exception as exc:
            errors.append(f"关闭 portal 失败：{exc}")

        self._reset_state_after_failure()

        if errors:
            return self._failure_result("close", "；".join(errors))

        return {
            "success": True,
            "action": "close",
            "message": "Chrome DevTools MCP 已关闭。",
            "data": {},
        }

    def list_tools(self) -> Dict[str, Any]:
        """返回当前 MCP server 暴露的工具列表。"""
        connect_result = self._ensure_connected()
        if not connect_result["success"]:
            return connect_result

        return {
            "success": True,
            "action": "list_tools",
            "message": "工具列表获取成功。",
            "data": {
                "tool_count": len(self._tools_cache or []),
                "tools": self._tools_cache or [],
            },
        }

    # -------------------------------------------------------------------------
    # 页面动作方法
    # -------------------------------------------------------------------------
    def navigate(self, url: str) -> Dict[str, Any]:
        """导航到指定网页。"""
        return self._call_tool("navigate_page", {"url": url})

    def wait_for(
        self,
        text: str | List[str],
        timeout_ms: int = 10000,
    ) -> Dict[str, Any]:
        """等待页面中出现指定文本。

        当前版本的 Chrome DevTools MCP `wait_for` 工具只接受 `text`，
        而且要求是非空字符串列表，因此这里做统一封装。
        """
        text_list = [item for item in ([text] if isinstance(text, str) else list(text)) if str(item).strip()]
        if not text_list:
            return self._failure_result("wait_for", "wait_for 需要至少一个非空文本。")

        arguments: Dict[str, Any] = {
            "text": text_list,
            "timeout": timeout_ms,
        }
        return self._call_tool("wait_for", arguments)

    def snapshot(
        self,
        verbose: bool = False,
        file_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """获取当前页面快照。"""
        arguments: Dict[str, Any] = {"verbose": verbose}
        if file_path:
            arguments["filePath"] = file_path
        return self._call_tool("take_snapshot", arguments)

    def fill(self, uid: str, value: str, include_snapshot: bool = False) -> Dict[str, Any]:
        """填写单个字段。"""
        if not str(uid).strip():
            return self._failure_result("fill", "fill 需要非空 uid。")
        return self._call_tool(
            "fill",
            {
                "uid": uid,
                "value": value,
                "includeSnapshot": include_snapshot,
            },
        )

    def fill_form(
        self,
        elements: List[Dict[str, Any]],
        include_snapshot: bool = False,
    ) -> Dict[str, Any]:
        """批量填写表单。

        字段结构建议：
        [
          {"uid": "6_12", "value": "alice"},
          {"uid": "6_15", "value": "alice@example.com"}
        ]

        优先尝试官方 fill_form 工具；如果失败，则降级为逐个调用 fill。
        """
        normalized_elements: List[Dict[str, Any]] = []
        for element in elements:
            uid = str(element.get("uid", "")).strip()
            if not uid:
                return self._failure_result("fill_form", "fill_form 的每个元素都必须提供 uid。")
            normalized_elements.append(
                {
                    "uid": uid,
                    "value": str(element.get("value", "")),
                }
            )

        try_fill_form = self._call_tool(
            "fill_form",
            {
                "elements": normalized_elements,
                "includeSnapshot": include_snapshot,
            },
        )
        if try_fill_form["success"]:
            return try_fill_form

        # 降级方案：逐字段填写，保证第一版的可用性。
        results: List[Dict[str, Any]] = []
        for element in normalized_elements:
            uid = str(element.get("uid", "")).strip()
            value = str(element.get("value", ""))
            result = self.fill(uid=uid, value=value, include_snapshot=include_snapshot)
            results.append(result)

            if not result["success"]:
                return {
                    "success": False,
                    "action": "fill_form",
                    "message": "逐字段填写表单时发生失败。",
                    "data": {
                        "results": results,
                    },
                }

        return {
            "success": True,
            "action": "fill_form",
            "message": "已通过逐字段降级方案完成表单填写。",
            "data": {
                "results": results,
                "elements": normalized_elements,
            },
        }

    def click(self, uid: str, include_snapshot: bool = False, dbl_click: bool = False) -> Dict[str, Any]:
        """点击指定元素。"""
        if not str(uid).strip():
            return self._failure_result("click", "click 需要非空 uid。")
        return self._call_tool(
            "click",
            {
                "uid": uid,
                "includeSnapshot": include_snapshot,
                "dblClick": dbl_click,
            },
        )

    def press_key(self, key: str, include_snapshot: bool = False) -> Dict[str, Any]:
        """按下单个按键或组合键。"""
        if not str(key).strip():
            return self._failure_result("press_key", "press_key 需要非空 key。")
        return self._call_tool(
            "press_key",
            {
                "key": key,
                "includeSnapshot": include_snapshot,
            },
        )

    def type_text(self, text: str, submit_key: Optional[str] = None) -> Dict[str, Any]:
        """向当前已聚焦输入框输入文本。"""
        if text is None:
            return self._failure_result("type_text", "type_text 需要非空 text。")

        arguments: Dict[str, Any] = {"text": str(text)}
        if submit_key:
            arguments["submitKey"] = submit_key
        return self._call_tool("type_text", arguments)

    def screenshot(
        self,
        file_path: Optional[str] = None,
        full_page: bool = False,
        uid: Optional[str] = None,
    ) -> Dict[str, Any]:
        """截取当前页面截图。"""
        arguments: Dict[str, Any] = {"fullPage": full_page}
        if file_path:
            arguments["filePath"] = file_path
        if uid:
            arguments["uid"] = uid
        return self._call_tool("take_screenshot", arguments)

    def get_current_url(self) -> Dict[str, Any]:
        """获取当前页面 URL。

        这里不依赖 list_pages 的具体返回结构，而是直接执行浏览器脚本读取 location.href，
        这样在不同版本下通常更稳。
        """
        return self._call_tool(
            "evaluate_script",
            {"function": "() => window.location.href"},
        )

    # -------------------------------------------------------------------------
    # 内部辅助方法
    # -------------------------------------------------------------------------
    def _build_server_parameters(self) -> StdioServerParameters:
        """根据当前配置构造 MCP server 启动参数。"""
        final_args = list(self.args)

        if self.auto_connect:
            final_args.append("--autoConnect")

        if self.browser_url:
            final_args.append(f"--browser-url={self.browser_url}")

        merged_env = dict(os.environ)
        merged_env.update(self.env)

        return StdioServerParameters(
            command=self.command,
            args=final_args,
            env=merged_env,
            cwd=self.cwd,
        )

    def _ensure_connected(self) -> Dict[str, Any]:
        """在执行任何工具动作前，确保 MCP 连接已经建立。"""
        if self._initialized and self._session is not None:
            return {
                "success": True,
                "action": "ensure_connected",
                "message": "连接已就绪。",
                "data": {},
            }
        return self.connect()

    def _call_tool(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """调用 MCP tool，并统一格式化结果。"""
        connect_result = self._ensure_connected()
        if not connect_result["success"]:
            return connect_result

        if self._session is None or self._portal is None:
            return self._failure_result(tool_name, "MCP 会话未初始化。")

        try:
            result = self._portal.call(
                self._session.call_tool,
                tool_name,
                arguments or {},
            )
            return self._normalize_tool_result(tool_name, result)
        except Exception as exc:
            return self._failure_result(tool_name, f"工具调用失败：{exc}")

    def _normalize_tool_result(self, action: str, result: Any) -> Dict[str, Any]:
        """把 MCP 的原始返回结果统一整理成结构化字典。"""
        raw_data = result.model_dump() if hasattr(result, "model_dump") else {"raw": str(result)}
        text_content = self._extract_text_from_result(raw_data.get("content", []))
        structured_content = raw_data.get("structuredContent")
        is_error = bool(raw_data.get("isError"))

        return {
            "success": not is_error,
            "action": action,
            "message": text_content or ("调用成功。" if not is_error else "调用失败。"),
            "data": {
                "text": text_content,
                "structured_content": structured_content,
                "raw": raw_data,
            },
        }

    def _extract_text_from_result(self, content: Any) -> str:
        """尽量从 MCP 返回的 content 块中提取可读文本。"""
        if isinstance(content, str):
            return content

        if not isinstance(content, list):
            return str(content)

        text_parts: List[str] = []
        for item in content:
            if hasattr(item, "model_dump"):
                item = item.model_dump()

            if not isinstance(item, dict):
                text_parts.append(str(item))
                continue

            item_type = item.get("type")
            if item_type == "text":
                text_parts.append(str(item.get("text", "")))
            elif item_type == "json":
                text_parts.append(json.dumps(item.get("json", {}), ensure_ascii=False))
            else:
                text_parts.append(json.dumps(item, ensure_ascii=False))

        return "\n".join(part for part in text_parts if part).strip()

    def _failure_result(self, action: str, message: str) -> Dict[str, Any]:
        """统一构造失败返回结构。"""
        return {
            "success": False,
            "action": action,
            "message": message,
            "data": {},
        }

    def _reset_state_after_failure(self) -> None:
        """在连接失败或关闭完成后，重置本地状态。

        注意这里只负责清理 Python 侧引用，不负责调用异步退出逻辑。
        异步上下文的真正退出应由 `close()` 中的 wrapper 负责。
        """
        self._portal_cm = None
        self._portal = None
        self._stdio_cm = None
        self._stdio_wrapper = None
        self._session = None
        self._session_wrapper = None
        self._tools_cache = None
        self._initialized = False


def run_connectivity_demo() -> None:
    """测试 Chrome DevTools MCP 是否已正确配置并可成功连接。"""
    _configure_console_utf8()
    print("=" * 60)
    print("Chrome DevTools MCP 连通性测试")
    print("=" * 60)

    client = ChromeDevToolsMCPClient()
    try:
        connect_result = client.connect()
        print(json.dumps(connect_result, ensure_ascii=False, indent=2))

        if not connect_result["success"]:
            return

        tools_result = client.list_tools()
        print("\n可用工具列表：")
        print(json.dumps(tools_result, ensure_ascii=False, indent=2))
    finally:
        close_result = client.close()
        print("\n关闭结果：")
        print(json.dumps(close_result, ensure_ascii=False, indent=2))


def run_navigation_demo(url: str = "https://example.com") -> None:
    """测试最小页面导航流程。"""
    _configure_console_utf8()
    print("=" * 60)
    print("Chrome DevTools MCP 页面导航测试")
    print("=" * 60)
    print(f"目标网址：{url}")

    client = ChromeDevToolsMCPClient()
    try:
        connect_result = client.connect()
        print("\n连接结果：")
        print(json.dumps(connect_result, ensure_ascii=False, indent=2))
        if not connect_result["success"]:
            return

        navigate_result = client.navigate(url)
        print("\n导航结果：")
        print(json.dumps(navigate_result, ensure_ascii=False, indent=2))

        snapshot_result = client.snapshot()
        print("\n页面快照结果：")
        print(json.dumps(snapshot_result, ensure_ascii=False, indent=2))

        current_url_result = client.get_current_url()
        print("\n当前地址结果：")
        print(json.dumps(current_url_result, ensure_ascii=False, indent=2))
    finally:
        close_result = client.close()
        print("\n关闭结果：")
        print(json.dumps(close_result, ensure_ascii=False, indent=2))


def _configure_console_utf8() -> None:
    """尽量让 Windows 控制台支持 UTF-8 输出。"""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


if __name__ == "__main__":
    # run_connectivity_demo()
    run_navigation_demo()
