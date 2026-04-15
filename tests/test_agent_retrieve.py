"""本地知识库 retrieve 工具测试。"""

from my_react_agent_langchain.tools.retrieve import RetrieveTool


def test_retrieve_tool_can_return_local_knowledge_results() -> None:
    """验证 retrieve 工具可以返回本地知识库中的相关片段。"""
    tool = RetrieveTool()
    query = "Happy-LLM 这个项目主要讲什么？"
    result = tool.run(query)

    assert result
    assert isinstance(result, str)
    assert "Happy-LLM" in result or "知识片段" in result


def test_retrieve_tool_handles_empty_input() -> None:
    """验证 retrieve 工具在输入为空时会返回明确错误提示。"""
    tool = RetrieveTool()
    result = tool.run("   ")

    assert result == "知识库检索失败：输入不能为空。"


def run_demo() -> None:
    """以脚本方式运行时，展示 retrieve 工具的实际检索效果。"""
    print("=" * 60)
    print("测试：retrieve 工具")
    print("=" * 60)

    tool = RetrieveTool()
    query = "Happy-LLM 这个项目主要讲什么？"
    result = tool.run(query)

    print(f"检索问题：{query}")
    print("\n检索结果：")
    print(result)


if __name__ == "__main__":
    run_demo()
