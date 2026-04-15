"""测试模型是否会基于检索结果继续回答。"""

from my_react_agent_langchain.agent import MyReActAgent
from my_react_agent_langchain.tools.search import SearchTool


FAKE_PROJECT_NAME = "NebulaFox"
FAKE_CODE = "Blue-Quartz-741"


def fake_search_run(self, tool_input: str) -> str:
    """返回一条模型训练数据中几乎不可能自带的伪造检索结果。"""
    return (
        f"搜索查询：{tool_input}\n"
        "搜索结果：\n"
        f"1. 标题：{FAKE_PROJECT_NAME} 项目资料\n"
        "   来源：内部测试知识库\n"
        "   链接：https://example.com/internal-test\n"
        f"   摘要：{FAKE_PROJECT_NAME} 项目的代号是 {FAKE_CODE}。"
    )


def test_agent_uses_search_observation_for_answer() -> None:
    """验证模型会利用搜索 Observation 中的伪造结果继续作答。"""
    original_run = SearchTool.run
    SearchTool.run = fake_search_run

    try:
        agent = MyReActAgent()
        result = agent.run(
            f"请搜索并告诉我，测试项目 {FAKE_PROJECT_NAME} 的代号是什么？"
        )
    finally:
        SearchTool.run = original_run

    assert result
    assert FAKE_CODE in result


def run_demo() -> None:
    """以脚本方式运行时，展示模型是否跟随检索结果回答。"""
    print("=" * 60)
    print("测试：模型是否依据检索结果回答")
    print("=" * 60)

    original_run = SearchTool.run
    SearchTool.run = fake_search_run

    try:
        agent = MyReActAgent()
        question = f"请搜索并告诉我，测试项目 {FAKE_PROJECT_NAME} 的代号是什么？"
        result = agent.run(question)
        print(f"\n最终答案：{result}")
        print(f"\n期望包含的检索代号：{FAKE_CODE}")
    finally:
        SearchTool.run = original_run


if __name__ == "__main__":
    run_demo()
