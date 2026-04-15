"""测试 agent 是否会基于真实浏览器工具完成网页字段填写。"""

from pathlib import Path
import sys

from my_react_agent_langchain.agent import MyReActAgent


REAL_FORM_URL = (
    "https://xiaomi.jobs.f.mioffice.cn/campus/resume/"
    "7613723893248969023/apply?spread=J7NS6YR"
)
REAL_WAIT_TEXT = "基本信息"
REAL_SCREENSHOT_PATH = str(
    (Path(__file__).resolve().parent / "agent_browser_fill_form_real_demo.png")
)


def test_agent_can_answer_browser_task_with_real_tool() -> None:
    """验证 agent 能对网页填写任务给出非空结果。"""
    agent = MyReActAgent()
    question = (
        "请打开这个网页并只做填写测试，不要提交："
        f"{REAL_FORM_URL}。"
        "请把“姓名”填写为“测试姓名-Agent”，"
        "把“邮箱”填写为“agent.test@example.com”。"
        "页面出现“基本信息”后再开始操作。"
        "不要点击提交按钮。"
    )
    result = agent.run(question)

    assert result
    assert isinstance(result, str)


def test_real_browser_task_history_is_recorded() -> None:
    """验证真实网页任务执行后会记录历史。"""
    agent = MyReActAgent()
    question = (
        "请打开网页并做字段填写测试，不要提交。"
        f"网址是：{REAL_FORM_URL}。"
        "把姓名改成“测试姓名-History”，把邮箱改成“history.test@example.com”。"
    )
    agent.run(question)

    history = agent.get_history()
    assert len(history) == 1
    assert history[0]["input"] == question
    assert "output" in history[0]
    assert "messages" in history[0]


def run_demo() -> None:
    """以脚本方式运行时，展示 agent 调用真实浏览器工具的过程。"""
    _configure_console_utf8()
    print("=" * 60)
    print("测试：Agent 基于真实浏览器工具填写页面字段")
    print("=" * 60)

    agent = MyReActAgent()
    question = (
        "请打开这个网页并只做填写测试，不要提交："
        f"{REAL_FORM_URL}。"
        "请把“姓名”填写为“测试姓名-Agent”，"
        "把“邮箱”填写为“agent.test@example.com”。"
        f"页面出现“{REAL_WAIT_TEXT}”后再开始操作。"
        "不要点击提交按钮。"
        f"截图保存到：{REAL_SCREENSHOT_PATH}。"
    )
    result = agent.run(question)

    print(f"\n最终答案：{result}")

    print("\n" + "=" * 60)
    print("查看历史记录")
    print("=" * 60)
    for index, record in enumerate(agent.get_history(), start=1):
        print(f"记录 {index}")
        print(f"输入：{record['input']}")
        print(f"输出：{record['output']}")
        print(f"消息数量：{len(record['messages'])}")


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
    run_demo()
