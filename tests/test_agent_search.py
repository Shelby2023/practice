"""搜索测试：验证 LangChain Agent 的搜索主链路。"""

from my_react_agent_langchain.agent import MyReActAgent


def test_agent_can_handle_search_question() -> None:
    """验证 agent 可以处理一个需要搜索的问题。"""
    agent = MyReActAgent()
    result = agent.run("Python 编程语言是什么时候发布的？请告诉我具体年份。")

    assert result
    assert isinstance(result, str)


def test_search_history_is_recorded() -> None:
    """验证搜索问题执行后会写入历史记录。"""
    agent = MyReActAgent()
    question = "LangChain 是什么？请简要说明。"
    agent.run(question)

    history = agent.get_history()
    assert len(history) == 1
    assert history[0]["input"] == question
    assert "output" in history[0]
    assert "messages" in history[0]


def run_demo() -> None:
    """以脚本方式运行时，输出更易读的搜索测试结果。"""
    print("=" * 60)
    print("测试 1：搜索问题")
    print("=" * 60)
    agent = MyReActAgent()
    # question = "Python 编程语言是什么时候发布的？请告诉我具体年份。"
    question = "2025年苹果公司发布的最新款手机是哪一款？最畅销的手机是哪一款？其卖点是什么？"
    result = agent.run(question)
    print(f"\n最终答案：{result}")

    # print("\n" + "=" * 60)
    # print("测试 2：查看历史记录")
    # print("=" * 60)
    # for index, record in enumerate(agent.get_history(), start=1):
    #     print(f"记录 {index}")
    #     print(f"输入：{record['input']}")
    #     print(f"输出：{record['output']}")
    #     print(f"消息数量：{len(record['messages'])}")


if __name__ == "__main__":
    run_demo()
