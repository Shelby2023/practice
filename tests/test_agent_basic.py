"""基础测试：验证 LangChain Agent 的最小可运行链路。"""

from my_react_agent_langchain.agent import MyReActAgent


def test_agent_can_initialize() -> None:
    """验证 agent 可以正常实例化。"""
    agent = MyReActAgent()
    assert agent is not None


def test_agent_can_handle_simple_calculation() -> None:
    """验证 agent 可以处理一个简单的计算问题。"""
    agent = MyReActAgent()
    result = agent.run("请帮我计算：(25 + 15) * 3 - 8 的结果是多少？")

    assert result
    assert isinstance(result, str)


def test_agent_history_is_recorded() -> None:
    """验证 agent 在执行后会记录历史。"""
    agent = MyReActAgent()
    agent.run("请帮我计算：12 * 3 的结果是多少？")

    history = agent.get_history()
    assert len(history) == 1
    assert history[0]["input"] == "请帮我计算：12 * 3 的结果是多少？"
    assert "output" in history[0]


def run_demo() -> None:
    """以脚本方式运行时，输出更易读的测试结果。"""
    print("=" * 60)
    print("测试 1：Agent 实例化")
    print("=" * 60)
    agent = MyReActAgent()
    print("实例化完成")

    print("\n" + "=" * 60)
    print("测试 2：简单计算")
    print("=" * 60)
    question = "请帮我计算：(99 + 98) * 3 - 8 的结果是多少？"
    result = agent.run(question)
    print(f"\n最终答案：{result}")

    print("\n" + "=" * 60)
    print("测试 3：查看历史记录")
    print("=" * 60)
    for index, record in enumerate(agent.get_history(), start=1):
        print(f"记录 {index}")
        print(f"输入：{record['input']}")
        print(f"输出：{record['output']}")
        print(f"消息数量：{len(record['messages'])}")


if __name__ == "__main__":
    run_demo()
