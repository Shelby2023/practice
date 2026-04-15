"""封装基于 Chrome DevTools MCP 的网页表单填写工具。"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from my_react_agent_langchain.browser.mcp_client import ChromeDevToolsMCPClient
from my_react_agent_langchain.tools.base import BaseAgentTool


class BrowserFillFormInputSchema(BaseModel):
    """网页填表工具的结构化输入定义。

    这里不再使用简单字符串，而是直接要求结构化参数，
    这样更适合固定网址、固定字段、固定流程的自动化场景。
    """

    url: str = Field(..., description="需要打开并填写表单的目标网址。")
    fields: List[Dict[str, Any]] = Field(
        ...,
        description=(
            "需要填写的字段列表。每项至少包含 uid 或 label，再配合 value。"
            "例如：{'label': '姓名', 'value': 'alice'} 或 {'uid': '6_12', 'value': 'alice'}。"
        ),
    )
    submit_uid: Optional[str] = Field(
        default=None,
        description="提交按钮或保存按钮的 uid。若为空则只填写不提交。",
    )
    submit_label: Optional[str] = Field(
        default=None,
        description="提交按钮或保存按钮的可见文本。若未提供 submit_uid，可通过该文本从快照中解析按钮 uid。",
    )
    wait_text: Optional[str] = Field(
        default=None,
        description="页面加载完成后，需要等待出现的关键文本。",
    )
    success_uid: Optional[str] = Field(
        default=None,
        description="提交后用于判断成功的元素 uid。",
    )
    success_text: Optional[str] = Field(
        default=None,
        description="提交后用于判断成功的文本。",
    )
    screenshot_path: Optional[str] = Field(
        default=None,
        description="可选的截图保存路径。若为空，由浏览器工具自行决定。",
    )
    snapshot_verbose: bool = Field(
        default=False,
        description="是否获取更详细的页面快照。默认 False。",
    )


class BrowserFillFormTool(BaseAgentTool):
    """使用 Chrome DevTools MCP 完成固定网页表单填写任务。"""

    name = "browser_fill_form"
    description = (
        "用于在固定网址下自动填写页面中的固定内容，并按需要点击提交。"
        "适合处理结构明确的网页表单任务，例如打开某个页面、填写一组固定字段、点击提交并验证是否成功。"
        "该工具返回的是执行过程和执行结果，而不是对页面内容的开放式分析。"
    )
    input_hint = (
        "输入必须是结构化任务信息，至少包含 url 和 fields。"
        "fields 中建议使用 label 或 uid，而不是 selector。"
        "可选包含 submit_uid、submit_label、wait_text、success_uid、success_text、screenshot_path。"
        "默认会尝试覆盖已有值，而不是在原值后面追加。"
    )
    args_schema = BrowserFillFormInputSchema

    def __init__(self) -> None:
        super().__init__()
        self.browser = ChromeDevToolsMCPClient()

    def run(self, tool_input: str) -> str:
        """兼容基类接口的保底实现。

        实际通过 LangChain StructuredTool 调用时，会直接走 `_invoke`，
        因此这里主要用于兼容简单字符串场景。
        """
        return self._format_failure_result(
            "当前网页填表工具需要结构化输入，请传入 url、fields 等参数，而不是单个字符串。"
        )

    def _invoke(
        self,
        url: str,
        fields: List[Dict[str, Any]],
        submit_uid: Optional[str] = None,
        submit_label: Optional[str] = None,
        wait_text: Optional[str] = None,
        success_uid: Optional[str] = None,
        success_text: Optional[str] = None,
        screenshot_path: Optional[str] = None,
        snapshot_verbose: bool = False,
    ) -> str:
        """LangChain 实际调用入口。

        这里直接接收结构化参数，并组装成统一任务对象交给后续流程处理。
        """
        task = self._parse_task_input(
            url=url,
            fields=fields,
            submit_uid=submit_uid,
            submit_label=submit_label,
            wait_text=wait_text,
            success_uid=success_uid,
            success_text=success_text,
            screenshot_path=screenshot_path,
            snapshot_verbose=snapshot_verbose,
        )
        if not task["success"]:
            return self._format_failure_result(task["message"])

        workflow_result = self._execute_fill_workflow(task["data"])
        if not workflow_result["success"]:
            return self._format_failure_result(
                workflow_result["message"],
                workflow_result.get("data"),
            )

        return self._format_success_result(workflow_result["data"])

    def _parse_task_input(
        self,
        url: str,
        fields: List[Dict[str, Any]],
        submit_uid: Optional[str] = None,
        submit_label: Optional[str] = None,
        wait_text: Optional[str] = None,
        success_uid: Optional[str] = None,
        success_text: Optional[str] = None,
        screenshot_path: Optional[str] = None,
        snapshot_verbose: bool = False,
    ) -> Dict[str, Any]:
        """校验并整理网页填表任务输入。"""
        normalized_url = (url or "").strip()
        if not normalized_url:
            return {"success": False, "message": "网页填表失败：url 不能为空。", "data": {}}

        if not isinstance(fields, list) or not fields:
            return {"success": False, "message": "网页填表失败：fields 必须是非空列表。", "data": {}}

        normalized_fields: List[Dict[str, Any]] = []
        for index, field in enumerate(fields, start=1):
            uid = str(field.get("uid", "")).strip()
            label = str(field.get("label", "")).strip()
            selector = str(field.get("selector", "")).strip()

            # 兼容旧字段名 selector：在 MCP 路线下把它当作一种“定位提示”，
            # 但不再直接传给底层工具。
            if not uid and not label and not selector:
                return {
                    "success": False,
                    "message": f"网页填表失败：第 {index} 个字段缺少 uid、label 或 selector。",
                    "data": {},
                }

            normalized_fields.append(
                {
                    "uid": uid or None,
                    "label": label or selector or None,
                    "value": str(field.get("value", "")),
                }
            )

        return {
            "success": True,
            "message": "任务解析成功。",
            "data": {
                "url": normalized_url,
                "fields": normalized_fields,
                "submit_uid": (submit_uid or "").strip() or None,
                "submit_label": (submit_label or "").strip() or None,
                "wait_text": (wait_text or "").strip() or None,
                "success_uid": (success_uid or "").strip() or None,
                "success_text": (success_text or "").strip() or None,
                "screenshot_path": (screenshot_path or "").strip() or None,
                "snapshot_verbose": bool(snapshot_verbose),
            },
        }

    def _execute_fill_workflow(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """执行网页填表主流程。"""
        connect_result = self.browser.connect()
        if not connect_result["success"]:
            return connect_result

        navigate_result = self.browser.navigate(task["url"])
        if not navigate_result["success"]:
            return navigate_result

        # 当前 MCP 的 wait_for 基于文本，因此这里只接受 wait_text。
        if task.get("wait_text"):
            wait_result = self.browser.wait_for(
                text=task.get("wait_text"),
            )
            if not wait_result["success"]:
                return wait_result

        snapshot_result = self.browser.snapshot(
            verbose=task.get("snapshot_verbose", False),
        )
        if not snapshot_result["success"]:
            return snapshot_result

        snapshot_text = self._extract_result_text(snapshot_result)
        resolved_fields = self._resolve_field_uids(task["fields"], snapshot_text)
        if not resolved_fields["success"]:
            return resolved_fields

        fill_result = self._fill_fields_with_overwrite(resolved_fields["data"]["resolved_fields"])
        if not fill_result["success"]:
            return fill_result

        verification_snapshot_result = self.browser.snapshot(
            verbose=task.get("snapshot_verbose", False),
        )
        if not verification_snapshot_result["success"]:
            return verification_snapshot_result

        verification_snapshot_text = self._extract_result_text(verification_snapshot_result)
        verification_result = self._verify_filled_values(
            resolved_fields["data"]["resolved_fields"],
            verification_snapshot_text,
        )

        click_result: Optional[Dict[str, Any]] = None
        resolved_submit = self._resolve_click_target(
            uid=task.get("submit_uid"),
            label=task.get("submit_label"),
            snapshot_text=snapshot_text,
        )
        if resolved_submit["success"] and resolved_submit["data"].get("uid"):
            click_result = self.browser.click(resolved_submit["data"]["uid"])
            if not click_result["success"]:
                return click_result

        success_wait_result: Optional[Dict[str, Any]] = None
        if task.get("success_text"):
            success_wait_result = self.browser.wait_for(text=task.get("success_text"))
            if not success_wait_result["success"]:
                return success_wait_result

        current_url_result = self.browser.get_current_url()
        screenshot_result = self.browser.screenshot(file_path=task.get("screenshot_path"))

        return {
            "success": True,
            "message": "网页填表流程执行成功。",
            "data": {
                "url": task["url"],
                "fields": resolved_fields["data"]["resolved_fields"],
                "submit_uid": resolved_submit["data"].get("uid") if resolved_submit["success"] else None,
                "snapshot": snapshot_result,
                "fill_result": fill_result,
                "verification_snapshot": verification_snapshot_result,
                "verification_result": verification_result,
                "click_result": click_result,
                "success_wait_result": success_wait_result,
                "current_url_result": current_url_result,
                "screenshot_result": screenshot_result,
            },
        }

    def _format_success_result(self, data: Dict[str, Any]) -> str:
        """将成功执行结果整理成适合 agent 使用的观察文本。"""
        lines = [
            "网页填表执行成功。",
            f"目标网址：{data.get('url')}",
            "已填写字段：",
        ]

        for index, field in enumerate(data.get("fields", []), start=1):
            value = str(field.get("value", ""))
            preview_value = value if len(value) <= 80 else value[:80] + "..."
            label = field.get("label") or "未提供标签"
            lines.append(
                f"{index}. label={label} uid={field.get('uid')} value={preview_value}"
            )

        current_url_result = data.get("current_url_result") or {}
        screenshot_result = data.get("screenshot_result") or {}

        lines.append("")
        lines.append("执行摘要：")
        lines.append(
            f"- 当前页面 URL：{self._extract_result_text(current_url_result) or '未获取到'}"
        )
        lines.append(
            f"- 截图结果：{self._extract_result_text(screenshot_result) or '未返回截图信息'}"
        )
        verification_result = data.get("verification_result") or {}
        lines.append(
            f"- 填写校验：{verification_result.get('message', '未执行')}"
        )

        # 默认只输出关键摘要，避免把整页快照全文塞进结果中。
        lines.append("")
        lines.append("关键阶段结果：")
        lines.append(f"- 填表结果：{self._extract_result_text(data.get('fill_result')) or '无'}")
        lines.append(
            f"- 初始快照摘要：{self._summarize_snapshot_for_fields(data.get('snapshot'), data.get('fields')) or '无'}"
        )
        lines.append(
            f"- 校验快照摘要：{self._summarize_snapshot_for_fields(data.get('verification_snapshot'), data.get('fields')) or '无'}"
        )

        if data.get("click_result") is not None:
            lines.append(
                f"- 提交点击：{self._extract_result_text(data.get('click_result')) or '无'}"
            )

        if data.get("success_wait_result") is not None:
            lines.append(
                f"- 成功校验：{self._extract_result_text(data.get('success_wait_result')) or '无'}"
            )

        return "\n".join(lines)

    def _verify_filled_values(
        self,
        resolved_fields: List[Dict[str, Any]],
        snapshot_text: str,
    ) -> Dict[str, Any]:
        """在填写后再次读取快照，确认字段值是否符合预期。"""
        verification_items: List[Dict[str, Any]] = []
        all_matched = True

        for field in resolved_fields:
            uid = str(field.get("uid") or "").strip()
            expected_value = str(field.get("value", ""))
            current_value = self._extract_value_from_snapshot(snapshot_text, uid)
            matched = current_value == expected_value
            if not matched:
                all_matched = False

            verification_items.append(
                {
                    "uid": uid,
                    "label": field.get("label"),
                    "expected_value": expected_value,
                    "actual_value": current_value,
                    "matched": matched,
                }
            )

        if all_matched:
            message = "填写后校验通过，字段值与预期一致。"
        else:
            message = "填写后校验未完全通过，部分字段值与预期不一致。"

        return {
            "success": all_matched,
            "message": message,
            "data": {
                "items": verification_items,
            },
        }

    def _fill_fields_with_overwrite(self, resolved_fields: List[Dict[str, Any]]) -> Dict[str, Any]:
        """按字段逐个覆盖写入，避免在已有值后面继续追加文本。"""
        step_results: List[Dict[str, Any]] = []

        for field in resolved_fields:
            uid = str(field.get("uid") or "").strip()
            value = str(field.get("value", ""))
            label = str(field.get("label") or "").strip()

            click_result = self.browser.click(uid)
            step_results.append(
                {
                    "step": "click",
                    "uid": uid,
                    "label": label,
                    "result": click_result,
                }
            )
            if not click_result["success"]:
                return {
                    "success": False,
                    "message": f"网页填表失败：字段 {label or uid} 点击失败。",
                    "data": {"steps": step_results},
                }

            # Windows / Linux 下 Control+A 更常见；当前环境是 Windows。
            select_all_result = self.browser.press_key("Control+A")
            step_results.append(
                {
                    "step": "select_all",
                    "uid": uid,
                    "label": label,
                    "result": select_all_result,
                }
            )
            if not select_all_result["success"]:
                return {
                    "success": False,
                    "message": f"网页填表失败：字段 {label or uid} 全选失败。",
                    "data": {"steps": step_results},
                }

            clear_result = self.browser.press_key("Backspace")
            step_results.append(
                {
                    "step": "clear",
                    "uid": uid,
                    "label": label,
                    "result": clear_result,
                }
            )
            if not clear_result["success"]:
                return {
                    "success": False,
                    "message": f"网页填表失败：字段 {label or uid} 清空失败。",
                    "data": {"steps": step_results},
                }

            type_result = self.browser.type_text(value)
            step_results.append(
                {
                    "step": "type_text",
                    "uid": uid,
                    "label": label,
                    "result": type_result,
                }
            )
            if not type_result["success"]:
                return {
                    "success": False,
                    "message": f"网页填表失败：字段 {label or uid} 输入失败。",
                    "data": {"steps": step_results},
                }

        return {
            "success": True,
            "message": "已通过逐字段覆盖写入完成表单填写。",
            "data": {
                "steps": step_results,
            },
        }

    def _resolve_field_uids(self, fields: List[Dict[str, Any]], snapshot_text: str) -> Dict[str, Any]:
        """根据快照内容为输入字段解析 uid。"""
        resolved_fields: List[Dict[str, Any]] = []
        elements: List[Dict[str, Any]] = []

        for index, field in enumerate(fields, start=1):
            resolved_uid = str(field.get("uid") or "").strip()
            label = str(field.get("label") or "").strip()

            if not resolved_uid:
                resolved_uid = self._find_input_uid_by_label(snapshot_text, label)

            if not resolved_uid:
                return {
                    "success": False,
                    "message": f"网页填表失败：无法从页面快照中定位第 {index} 个字段（label={label}）对应的输入框 uid。",
                    "data": {
                        "field": field,
                    },
                }

            resolved_field = {
                "uid": resolved_uid,
                "label": label or None,
                "value": str(field.get("value", "")),
            }
            resolved_fields.append(resolved_field)
            elements.append(
                {
                    "uid": resolved_uid,
                    "value": str(field.get("value", "")),
                }
            )

        return {
            "success": True,
            "message": "字段 uid 解析成功。",
            "data": {
                "resolved_fields": resolved_fields,
                "elements": elements,
            },
        }

    def _resolve_click_target(
        self,
        uid: Optional[str],
        label: Optional[str],
        snapshot_text: str,
    ) -> Dict[str, Any]:
        """为按钮点击动作解析 uid。"""
        normalized_uid = str(uid or "").strip()
        normalized_label = str(label or "").strip()

        if normalized_uid:
            return {
                "success": True,
                "message": "已直接使用 submit_uid。",
                "data": {"uid": normalized_uid},
            }

        if not normalized_label:
            return {
                "success": True,
                "message": "未提供提交动作，跳过点击。",
                "data": {"uid": None},
            }

        resolved_uid = self._find_action_uid_by_label(snapshot_text, normalized_label)
        if not resolved_uid:
            return {
                "success": False,
                "message": f"网页填表失败：无法从页面快照中定位按钮（label={normalized_label}）对应的 uid。",
                "data": {"label": normalized_label},
            }

        return {
            "success": True,
            "message": "按钮 uid 解析成功。",
            "data": {"uid": resolved_uid},
        }

    def _find_input_uid_by_label(self, snapshot_text: str, label: str) -> str:
        """根据标签文本，从快照中寻找最可能的输入框 uid。"""
        if not snapshot_text or not label:
            return ""

        parsed_lines = self._parse_snapshot_lines(snapshot_text)
        input_roles = ("textbox", "textarea", "searchbox", "combobox", "spinbutton")

        for index, line in enumerate(parsed_lines):
            searchable_text = f"{line['name']} {line['raw']}".lower()
            if label.lower() not in searchable_text:
                continue

            for candidate in parsed_lines[index + 1:index + 8]:
                if candidate["role"].lower() in input_roles:
                    return candidate["uid"]

        for line in parsed_lines:
            searchable_text = f"{line['name']} {line['raw']}".lower()
            if label.lower() in searchable_text and line["role"].lower() in input_roles:
                return line["uid"]

        return ""

    def _find_action_uid_by_label(self, snapshot_text: str, label: str) -> str:
        """根据按钮文本，从快照中寻找可点击元素 uid。"""
        if not snapshot_text or not label:
            return ""

        parsed_lines = self._parse_snapshot_lines(snapshot_text)
        action_roles = ("button", "link", "checkbox", "menuitem")
        for line in parsed_lines:
            searchable_text = f"{line['name']} {line['raw']}".lower()
            if label.lower() in searchable_text and line["role"].lower() in action_roles:
                return line["uid"]
        return ""

    def _parse_snapshot_lines(self, snapshot_text: str) -> List[Dict[str, str]]:
        """把 MCP 文本快照拆成带 uid/role/name 的结构化行。"""
        parsed_lines: List[Dict[str, str]] = []
        pattern = re.compile(
            r"^\s*uid=(?P<uid>\S+)\s+(?P<role>\S+)(?:\s+\"(?P<name>[^\"]*)\")?"
        )

        for raw_line in snapshot_text.splitlines():
            matched = pattern.match(raw_line)
            if not matched:
                continue

            parsed_lines.append(
                {
                    "uid": matched.group("uid"),
                    "role": matched.group("role"),
                    "name": matched.group("name") or "",
                    "raw": raw_line.strip(),
                }
            )

        return parsed_lines

    def _extract_value_from_snapshot(self, snapshot_text: str, uid: str) -> str:
        """从快照文本中提取指定 uid 对应元素的 value。"""
        if not snapshot_text or not uid:
            return ""

        value_pattern = re.compile(rf'uid={re.escape(uid)}\b.*?\bvalue="(?P<value>[^"]*)"')
        matched = value_pattern.search(snapshot_text)
        if not matched:
            return ""
        return matched.group("value")

    def _summarize_snapshot_for_fields(
        self,
        snapshot_result: Optional[Dict[str, Any]],
        fields: List[Dict[str, Any]],
    ) -> str:
        """只提取与目标字段相关的快照行，避免整页快照污染输出。"""
        snapshot_text = self._extract_result_text(snapshot_result)
        if not snapshot_text or not fields:
            return ""

        summary_lines: List[str] = []
        for field in fields:
            uid = str(field.get("uid") or "").strip()
            if not uid:
                continue

            matched_line = self._find_snapshot_line_by_uid(snapshot_text, uid)
            if matched_line:
                summary_lines.append(matched_line)

        return "\n".join(summary_lines)

    def _find_snapshot_line_by_uid(self, snapshot_text: str, uid: str) -> str:
        """在快照文本中找到指定 uid 的原始行。"""
        if not snapshot_text or not uid:
            return ""

        for line in snapshot_text.splitlines():
            if f"uid={uid}" in line:
                return line.strip()
        return ""

    def _format_failure_result(
        self,
        message: str,
        data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """统一整理失败结果。"""
        lines = [
            f"网页填表执行失败：{message}",
        ]

        if data:
            lines.append("补充信息：")
            try:
                lines.append(json.dumps(data, ensure_ascii=False, indent=2))
            except Exception:
                lines.append(str(data))

        return "\n".join(lines)

    def _extract_result_text(self, result: Optional[Dict[str, Any]]) -> str:
        """从浏览器动作返回结构中提取简洁文本。"""
        if not result:
            return ""

        if not isinstance(result, dict):
            return str(result)

        message = result.get("message", "")
        data = result.get("data", {})
        text = ""
        if isinstance(data, dict):
            text = str(data.get("text", "")).strip()

        if message and text:
            return f"{message} | {text}"
        if text:
            return text
        return str(message)
