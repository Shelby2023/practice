"""复合推理测试：验证多步数学问题的处理能力。"""

from my_react_agent_langchain.agent import MyReActAgent


def test_agent_can_handle_multistep_reasoning_question() -> None:
    """验证 agent 可以处理需要分步完成的数学推理问题。"""
    agent = MyReActAgent()
    question = (
        "如果一个班级有30个学生，其中60%是女生，那么男生有多少人？"
        "请先计算女生人数，再计算男生人数。"
    )
    result = agent.run(question)

    assert result
    assert isinstance(result, str)
    assert "18" in result or "12" in result


def test_reasoning_history_is_recorded() -> None:
    """验证复合推理问题执行后会写入历史记录。"""
    agent = MyReActAgent()
    question = (
        "如果一个班级有30个学生，其中60%是女生，那么男生有多少人？"
        "请先计算女生人数，再计算男生人数。"
    )
    agent.run(question)

    history = agent.get_history()
    assert len(history) == 1
    assert history[0]["input"] == question
    assert "output" in history[0]
    assert "messages" in history[0]


def run_demo() -> None:
    """以脚本方式运行时，展示复合推理题的执行效果。"""
    print("=" * 60)
    print("测试：复合推理问题")
    print("=" * 60)
    agent = MyReActAgent()
    question = (
        "如果一个班级有30个学生，其中60%是女生，那么男生有多少人？"
        "请先计算女生人数，再计算男生人数。"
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


if __name__ == "__main__":
    run_demo()
