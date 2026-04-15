"""测试 browser_fill_form 工具的执行链路。

这个文件同时包含两类测试：
1. 稳定的单元测试：使用 FakeMCPClient，不依赖真实浏览器环境。
2. 真实页面演示：连接本地 Chrome DevTools MCP，只测试“定位并填写姓名、邮箱”，不提交。
"""

from pathlib import Path
import sys

from my_react_agent_langchain.tools.browser_fill_form import BrowserFillFormTool


# 真实页面测试配置。
# 这里先只保留“打开页面 + 按标签名填写姓名和邮箱 + 截图”，不做提交动作。
# 当前版本工具优先走“snapshot -> label -> uid”的定位模式，因此这里配置标签文本。
REAL_FORM_URL = (
    "https://xiaomi.jobs.f.mioffice.cn/campus/resume/"
    "7613723893248969023/apply?spread=J7NS6YR"
)
REAL_NAME_LABEL = "姓名"
REAL_EMAIL_LABEL = "邮箱"
REAL_WAIT_TEXT = "基本信息"
REAL_SCREENSHOT_PATH = str(
    (Path(__file__).resolve().parent / "browser_fill_form_real_demo.png")
)


class FakeMCPClient:
    """用于测试的假浏览器客户端。

    这个假对象不依赖真实 Chrome DevTools MCP，
    只返回稳定、可预测的结果，便于验证工具层逻辑。
    """

    def __init__(self) -> None:
        self._filled_values: dict[str, str] = {}
        self._focused_uid: str = ""
        self._selection_active: bool = False

    def connect(self) -> dict:
        return {
            "success": True,
            "action": "connect",
            "message": "连接成功",
            "data": {},
        }

    def navigate(self, url: str) -> dict:
        return {
            "success": True,
            "action": "navigate",
            "message": f"已打开页面：{url}",
            "data": {"text": url},
        }

    def wait_for(self, text: str | list[str]) -> dict:
        wait_target = text[0] if isinstance(text, list) else text
        return {
            "success": True,
            "action": "wait_for",
            "message": f"等待成功：{wait_target}",
            "data": {"text": wait_target},
        }

    def snapshot(self, verbose: bool = False, file_path: str | None = None) -> dict:
        name_value = self._filled_values.get("1_2", "")
        email_value = self._filled_values.get("1_4", "")
        return {
            "success": True,
            "action": "snapshot",
            "message": "页面快照已获取",
            "data": {
                "text": (
                    "## Latest page snapshot\n"
                    'uid=1_0 RootWebArea "Example Form"\n'
                    '  uid=1_1 StaticText "姓名"\n'
                    f'  uid=1_2 textbox "" value="{name_value}"\n'
                    '  uid=1_3 StaticText "邮箱"\n'
                    f'  uid=1_4 textbox "" value="{email_value}"\n'
                    '  uid=1_5 button "提交"\n'
                )
            },
        }

    def fill_form(self, elements: list[dict], include_snapshot: bool = False) -> dict:
        for element in elements:
            uid = str(element.get("uid", "")).strip()
            value = str(element.get("value", ""))
            if uid:
                self._filled_values[uid] = value

        return {
            "success": True,
            "action": "fill_form",
            "message": "表单填写成功",
            "data": {"text": f"共填写 {len(elements)} 个字段"},
        }

    def click(self, uid: str, include_snapshot: bool = False, dbl_click: bool = False) -> dict:
        self._focused_uid = uid
        self._selection_active = False
        return {
            "success": True,
            "action": "click",
            "message": f"已点击：{uid}",
            "data": {"text": uid},
        }

    def press_key(self, key: str, include_snapshot: bool = False) -> dict:
        normalized_key = key.strip()
        if normalized_key == "Control+A":
            self._selection_active = True
        elif normalized_key == "Backspace" and self._focused_uid:
            if self._selection_active:
                self._filled_values[self._focused_uid] = ""
            self._selection_active = False

        return {
            "success": True,
            "action": "press_key",
            "message": f"按键成功：{normalized_key}",
            "data": {"text": normalized_key},
        }

    def type_text(self, text: str, submit_key: str | None = None) -> dict:
        if self._focused_uid:
            current_value = self._filled_values.get(self._focused_uid, "")
            if self._selection_active:
                current_value = ""
            self._filled_values[self._focused_uid] = current_value + text
        self._selection_active = False

        return {
            "success": True,
            "action": "type_text",
            "message": f"输入成功：{text}",
            "data": {"text": text},
        }

    def get_current_url(self) -> dict:
        return {
            "success": True,
            "action": "get_current_url",
            "message": "已获取当前地址",
            "data": {"text": "https://example.com/form/success"},
        }

    def screenshot(
        self,
        file_path: str | None = None,
        full_page: bool = False,
        uid: str | None = None,
    ) -> dict:
        final_path = file_path or "browser_fill_form_test.png"
        return {
            "success": True,
            "action": "screenshot",
            "message": "截图成功",
            "data": {"text": final_path},
        }


def test_browser_fill_form_tool_can_complete_workflow() -> None:
    """验证网页填表工具可以跑通完整流程。"""
    tool = BrowserFillFormTool()
    tool.browser = FakeMCPClient()

    result = tool._invoke(
        url="https://example.com/form",
        fields=[
            {"label": "姓名", "value": "alice"},
            {"label": "邮箱", "value": "alice@example.com"},
        ],
        wait_text="姓名",
        submit_label="提交",
        success_text="提交成功",
        screenshot_path="demo.png",
    )

    assert result
    assert "网页填表执行成功" in result
    assert "https://example.com/form" in result
    assert "label=姓名 uid=1_2" in result
    assert "label=邮箱 uid=1_4" in result
    assert "demo.png" in result


def test_browser_fill_form_tool_rejects_empty_fields() -> None:
    """验证网页填表工具会拒绝非法输入。"""
    tool = BrowserFillFormTool()
    tool.browser = FakeMCPClient()

    result = tool._invoke(
        url="https://example.com/form",
        fields=[],
    )

    assert "网页填表执行失败" in result
    assert "fields 必须是非空列表" in result


def run_real_page_demo() -> None:
    """连接真实页面，只测试姓名和邮箱输入框是否能写入内容。

    注意：
    1. 这个演示不会点击提交按钮。
    2. 当前版本默认通过“标签文本”定位输入框，因此需要确认页面上确实能看到“姓名”“邮箱”这两个标签。
    3. 如果页面需要等待某个稳定文本出现，可以补 REAL_WAIT_TEXT。
    """
    if not REAL_NAME_LABEL or not REAL_EMAIL_LABEL:
        raise ValueError(
            "真实页面测试前，请先在 test_browser_fill_form.py 中填写 "
            "REAL_NAME_LABEL 和 REAL_EMAIL_LABEL。"
        )

    _configure_console_utf8()
    print("=" * 60)
    print("测试：browser_fill_form 工具（真实页面，仅填写不提交）")
    print("=" * 60)
    print(f"目标页面：{REAL_FORM_URL}")
    print(f"截图路径：{REAL_SCREENSHOT_PATH}")

    tool = BrowserFillFormTool()
    result = tool._invoke(
        url=REAL_FORM_URL,
        fields=[
            {"label": REAL_NAME_LABEL, "value": "测试姓名-Alice"},
            {"label": REAL_EMAIL_LABEL, "value": "alice.test@example.com"},
        ],
        wait_text=REAL_WAIT_TEXT or None,
        screenshot_path=REAL_SCREENSHOT_PATH,
    )

    print(result)


def run_demo() -> None:
    """以脚本方式运行时，默认执行稳定的假客户端演示。"""
    _configure_console_utf8()
    print("=" * 60)
    print("测试：browser_fill_form 工具（FakeMCPClient）")
    print("=" * 60)

    tool = BrowserFillFormTool()
    tool.browser = FakeMCPClient()

    result = tool._invoke(
        url="https://example.com/form",
        fields=[
            {"label": "姓名", "value": "alice"},
            {"label": "邮箱", "value": "alice@example.com"},
        ],
        wait_text="姓名",
        submit_label="提交",
        success_text="提交成功",
        screenshot_path="demo.png",
    )

    print(result)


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
    # run_demo()
    run_real_page_demo()
