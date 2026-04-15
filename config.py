"""Project configuration for the LangChain-based ReAct agent."""

# LLM settings
# `LLM_API_KEY` is reserved for future compatible providers.
LLM_API_KEY = ""
LLM_PROVIDER = "ollama"
LLM_MODEL_NAME = "qwen3.5:4b"
# LLM_MODEL_NAME = "gemma4:e2b "
LLM_BASE_URL = "http://localhost:11434"
LLM_TIMEOUT = 60
LLM_TEMPERATURE = 0.3

# Agent runtime settings
AGENT_MAX_ITERATIONS = 5
AGENT_VERBOSE = True
AGENT_RETURN_INTERMEDIATE_STEPS = True
AGENT_HANDLE_PARSING_ERRORS = True

# SerpApi搜索（备选）- 获取API密钥：https://serpapi.com/
SERPAPI_API_KEY="ff0c80c0fe9dc4f9b4395a3dd3ec3a85e10d789372654a6f7814c74748e39b55"

# RAG / 知识库配置
DEFAULT_KNOWLEDGE_BASE_DIR = r"D:\AgentScope\HelloAgents\my_react_agent_langchain\knowledge_base\Happy-LLM-0727.pdf"
CHROMA_PERSIST_DIRECTORY = r"D:\AgentScope\HelloAgents\my_react_agent_langchain\rag\chroma_db"
CHROMA_COLLECTION_NAME = "happy_llm_knowledge"
DOCUMENT_MD5_INDEX_FILE = r"D:\AgentScope\HelloAgents\my_react_agent_langchain\rag\document_md5_index.json"

# 日志配置
AGENT_LOG_FILE = r"D:\AgentScope\HelloAgents\my_react_agent_langchain\logs\agent_runs.jsonl"
