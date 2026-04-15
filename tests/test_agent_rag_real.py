"""测试 agent 基于真实本地 RAG 检索结果回答问题的能力。"""

from my_react_agent_langchain.agent import MyReActAgent


def test_agent_can_answer_with_real_rag_context() -> None:
    """验证 agent 能基于本地知识库内容回答真实问题。"""
    agent = MyReActAgent()
    question = "Happy-LLM 这个项目主要讲什么？请简要概括。"
    result = agent.run(question)

    assert result
    assert isinstance(result, str)
    assert "Happy-LLM" in result or "大语言模型" in result or "教程" in result


def test_real_rag_history_is_recorded() -> None:
    """验证真实 RAG 问答执行后会写入历史记录。"""
    agent = MyReActAgent()
    question = "什么是 NLP？请根据本地知识库简要回答。"
    agent.run(question)

    history = agent.get_history()
    assert len(history) == 1
    assert history[0]["input"] == question
    assert "output" in history[0]
    assert "messages" in history[0]


def run_demo() -> None:
    """以脚本方式运行时，展示 agent 使用真实本地知识库回答问题的过程。"""
    print("=" * 60)
    print("测试 1：Agent 基于本地 RAG 回答项目简介问题")
    print("=" * 60)
    agent = MyReActAgent()

    question_1 = "指纹浏览器是什么？"
    result_1 = agent.run(question_1)
    print(f"\n最终答案：{result_1}")

    # print("\n" + "=" * 60)
    # print("测试 2：Agent 基于本地 RAG 回答概念问题")
    # print("=" * 60)
    # question_2 = "什么是 NLP？请根据本地知识库简要回答。"
    # result_2 = agent.run(question_2)
    # print(f"\n最终答案：{result_2}")
    #
    # print("\n" + "=" * 60)
    # print("查看历史记录")
    # print("=" * 60)
    # for index, record in enumerate(agent.get_history(), start=1):
    #     print(f"记录 {index}")
    #     print(f"输入：{record['input']}")
    #     print(f"输出：{record['output']}")
    #     print(f"消息数量：{len(record['messages'])}")


if __name__ == "__main__":
    run_demo()
