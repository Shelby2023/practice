"""测试 agent 是否会自动调用本地知识库 retrieve 工具。"""

from my_react_agent_langchain.agent import MyReActAgent
from my_react_agent_langchain.tools.retrieve import RetrieveTool


FAKE_KB_PROJECT = "AtlasNova"
FAKE_KB_FACT = "AtlasNova 的核心目标是构建一个可解释的大模型学习平台。"


def fake_retrieve_run(self, tool_input: str) -> str:
    """返回一条几乎不可能来自模型固有知识的伪造知识库结果。"""
    return (
        f"知识库检索查询：{tool_input}\n"
        "最相关的前 1 条知识片段：\n"
        "1. 标题：项目简介\n"
        "   文件：atlas_nova_manual.pdf\n"
        "   路径：D:/fake/atlas_nova_manual.pdf\n"
        "   类型：pdf\n"
        "   chunk_index：0\n"
        "   内容：\n"
        f"   {FAKE_KB_FACT}\n"
        "回答约束：\n"
        "1. 只能基于以上知识库片段回答问题。\n"
        "2. 如果以上片段不足以支持某个结论，请明确说明“根据当前知识库内容无法确定”。\n"
        "3. 不要使用知识库片段之外的常识、推测或训练知识补充答案。"
    )


def test_agent_uses_retrieve_observation_for_answer() -> None:
    """验证 agent 会调用 retrieve，并依据知识库 Observation 回答。"""
    original_run = RetrieveTool.run
    RetrieveTool.run = fake_retrieve_run

    try:
        agent = MyReActAgent()
        question = f"{FAKE_KB_PROJECT} 这个项目的核心目标是什么？"
        result = agent.run(question)
    finally:
        RetrieveTool.run = original_run

    assert result
    assert "可解释的大模型学习平台" in result


def test_rag_history_is_recorded() -> None:
    """验证本地知识库问答执行后会写入历史记录。"""
    original_run = RetrieveTool.run
    RetrieveTool.run = fake_retrieve_run

    try:
        agent = MyReActAgent()
        question = f"{FAKE_KB_PROJECT} 这个项目的核心目标是什么？"
        agent.run(question)
    finally:
        RetrieveTool.run = original_run

    history = agent.get_history()
    assert len(history) == 1
    assert history[0]["input"] == question
    assert "output" in history[0]
    assert "messages" in history[0]


def run_demo() -> None:
    """以脚本方式运行时，展示 agent 是否会自动使用本地知识库结果。"""
    print("=" * 60)
    print("测试：Agent 是否自动调用 retrieve")
    print("=" * 60)

    original_run = RetrieveTool.run
    RetrieveTool.run = fake_retrieve_run

    try:
        agent = MyReActAgent()
        question = f"{FAKE_KB_PROJECT} 这个项目的核心目标是什么？"
        result = agent.run(question)
        print(f"\n最终答案：{result}")
        print(f"\n期望包含的知识库事实：{FAKE_KB_FACT}")
    finally:
        RetrieveTool.run = original_run


if __name__ == "__main__":
    run_demo()
