# my_react_agent_langchain

一个基于 LangChain、Ollama 和本地工具集成的 ReAct Agent 项目，支持数学计算、本地知识库检索、联网搜索以及网页表单自动填写。

## 功能概览

- `calculate`：执行基础数学表达式计算
- `retrieve`：从本地知识库中检索相关内容
- `search`：通过 SerpApi 搜索互联网公开信息
- `browser_fill_form`：基于 Chrome DevTools MCP 执行网页表单填写

## 目录结构

```text
agent.py                  Agent 主入口
config.py                 项目配置
tools/                    工具实现
rag/                      知识库入库与检索
browser/                  Chrome DevTools MCP 客户端封装
prompts/                  系统提示词
logging/                  运行日志结构与写入
tests/                    测试文件
knowledge_base/           本地知识库文件
logs/                     运行日志输出
```

## 运行前提

- Python 3.11 及以上
- 本地可访问的 Ollama 服务
- 如需使用搜索功能，需要可用的 `SERPAPI_API_KEY`
- 如需使用网页自动化功能，需要可用的 Chrome DevTools MCP 环境

## 基本配置

项目主要配置位于 `config.py`，包括：

- Ollama 模型名称与地址
- Agent 最大迭代次数
- 搜索 API Key
- 知识库路径与 Chroma 持久化目录
- 日志文件路径

启动前请先根据本机环境调整这些配置。

## 基本使用

示例：

```python
from my_react_agent_langchain.agent import MyReActAgent

agent = MyReActAgent()
result = agent.run("请根据本地知识库说明什么是 NLP")
print(result)
```

## 知识库处理

如需构建或更新本地知识库，可运行：

```python
from my_react_agent_langchain.rag.ingest import ingest_documents

ingest_documents()
```

## 测试

测试文件位于 `tests/` 目录，可按需执行对应测试脚本或使用 `pytest` 运行。

