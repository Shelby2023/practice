"""统一导出项目中的提示词模板。"""

from my_react_agent_langchain.prompts.base_prompt import BASE_REACT_PROMPT
from my_react_agent_langchain.prompts.reasoning_prompt import (
    ENHANCED_REASONING_PROMPT,
)

# 默认导出增强版提示词，供 agent 直接使用。
MY_REACT_PROMPT = ENHANCED_REASONING_PROMPT

__all__ = [
    "BASE_REACT_PROMPT",
    "ENHANCED_REASONING_PROMPT",
    "MY_REACT_PROMPT",
]
