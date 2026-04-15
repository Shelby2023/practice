"""从本地 Chroma 知识库中检索相关片段。

这个文件只负责“查库”，不负责文档导入、切分和写入。
相当于rag summarize服务。

主要职责：
1. 从配置文件读取 Chroma 持久化目录和集合名称。
2. 初始化与入库阶段保持一致的 Ollama embedding 模型。
3. 加载已经建好的 Chroma 向量库。
4. 对用户查询执行相似度检索，返回最相关的前 k 条结果。
5. 将检索结果整理为更适合控制台查看和后续工具封装的格式。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from my_react_agent_langchain.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIRECTORY,
)


DEFAULT_CHROMA_PERSIST_DIR = Path(CHROMA_PERSIST_DIRECTORY)
DEFAULT_COLLECTION_NAME = CHROMA_COLLECTION_NAME
DEFAULT_RETRIEVAL_TOP_K = 3
DEFAULT_EMBEDDING_MODEL = "qwen3-embedding:4b"
DEFAULT_CANDIDATE_MULTIPLIER = 3


class KnowledgeRetriever:
    """封装本地知识库检索逻辑。"""

    def __init__(
        self,
        persist_directory: Path = DEFAULT_CHROMA_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        self.embeddings = self._build_embedding_model()
        self.vector_store = self._load_vector_store()

    def _build_embedding_model(self) -> OllamaEmbeddings:
        """初始化检索阶段使用的 embedding 模型。

        检索时必须与入库时使用同一个 embedding 模型，否则召回质量会明显下降。
        """
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return OllamaEmbeddings(
            model=self.embedding_model_name,
            base_url=base_url,
        )

    def _load_vector_store(self) -> Chroma:
        """连接到已经存在的 Chroma 向量库。"""
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory),
        )

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_RETRIEVAL_TOP_K,
    ) -> List[Dict[str, Any]]:
        """执行相似度检索并返回结构化结果。

        返回结果中尽量保留：
        - 文本片段
        - 来源文件
        - 标题
        - chunk 序号
        - 相似度分数（如果底层接口支持）
        """
        normalized_query = query.strip()
        if not normalized_query:
            return []

        # 先多取一些候选结果，再在本地做一次轻量去重。
        candidate_k = max(top_k, top_k * DEFAULT_CANDIDATE_MULTIPLIER)

        try:
            raw_results = self.vector_store.similarity_search_with_score(
                normalized_query,
                k=candidate_k,
            )
            results = [
                self._build_result_item(document, score)
                for document, score in raw_results
            ]
            return self._deduplicate_results(results, top_k=top_k)
        except Exception:
            # 某些底层实现或版本差异下不一定支持带分数检索，
            # 因此这里提供一个安全回退，至少保证能取回相关文档。
            raw_documents = self.vector_store.similarity_search(
                normalized_query,
                k=candidate_k,
            )
            results = [
                self._build_result_item(document, score=None)
                for document in raw_documents
            ]
            return self._deduplicate_results(results, top_k=top_k)

    def _build_result_item(
        self,
        document: Document,
        score: Optional[float],
    ) -> Dict[str, Any]:
        """将单条检索结果整理为统一结构。"""
        metadata = document.metadata or {}
        return {
            "content": document.page_content,
            "score": score,
            "file_name": metadata.get("file_name", ""),
            "source_path": metadata.get("source_path", ""),
            "heading": metadata.get("heading", ""),
            "chunk_index": metadata.get("chunk_index", ""),
            "doc_type": metadata.get("doc_type", ""),
            "document_md5": metadata.get("document_md5", ""),
        }

    def _deduplicate_results(
        self,
        results: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """对召回结果做轻量去重，避免内容高度重复的 chunk 同时返回。

        当前去重策略尽量简单直接：
        1. 先对文本做标准化，去掉多余空白和大小写差异。
        2. 如果标准化后文本完全相同，则视为重复。
        3. 如果前后两条文本的 Jaccard 相似度过高，也视为重复。

        这样可以先解决你当前最明显的“相邻重复 chunk 同时召回”问题，
        不改变整体检索链路。
        """
        deduplicated: List[Dict[str, Any]] = []
        seen_texts: List[str] = []

        for item in results:
            normalized_content = self._normalize_text(item.get("content", ""))
            if not normalized_content:
                continue

            if normalized_content in seen_texts:
                continue

            if any(
                self._is_highly_similar(normalized_content, existing_text)
                for existing_text in seen_texts
            ):
                continue

            deduplicated.append(item)
            seen_texts.append(normalized_content)

            if len(deduplicated) >= top_k:
                break

        return deduplicated

    def _normalize_text(self, text: str) -> str:
        """对文本做轻量标准化，便于比较重复内容。"""
        normalized = text.strip().lower()
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized

    def _is_highly_similar(
        self,
        current_text: str,
        existing_text: str,
        threshold: float = 0.9,
    ) -> bool:
        """用简单的词集合相似度判断两段文本是否高度重复。"""
        current_tokens = set(current_text.split())
        existing_tokens = set(existing_text.split())

        if not current_tokens or not existing_tokens:
            return False

        intersection = len(current_tokens & existing_tokens)
        union = len(current_tokens | existing_tokens)
        similarity = intersection / union if union else 0.0
        return similarity >= threshold

    def format_results(
        self,
        query: str,
        results: List[Dict[str, Any]],
    ) -> str:
        """将检索结果格式化为更适合控制台查看的文本。"""
        if not results:
            return (
                f"检索查询：{query}\n"
                "未检索到相关知识片段。"
            )

        lines: List[str] = [
            f"检索查询：{query}",
            f"最相关的前 {len(results)} 条知识片段：",
        ]

        for index, item in enumerate(results, start=1):
            content = (item.get("content") or "").strip()
            if len(content) > 300:
                content = content[:300] + "..."

            lines.append(f"{index}. 标题：{item.get('heading') or '未命名标题'}")
            lines.append(f"   文件：{item.get('file_name')}")
            lines.append(f"   路径：{item.get('source_path')}")
            lines.append(f"   类型：{item.get('doc_type')}")
            lines.append(f"   chunk_index：{item.get('chunk_index')}")

            # 分数在不同实现下不一定可用，因此这里只在有值时打印。
            score = item.get("score")
            if score is not None:
                lines.append(f"   score：{score}")

            lines.append("   内容：")
            lines.append(f"   {content}")

        return "\n".join(lines)


def run_demo(
    query: str = "什么是 NLP？",
    top_k: int = DEFAULT_RETRIEVAL_TOP_K,
) -> None:
    """提供一个可直接运行的最小检索演示。"""
    retriever = KnowledgeRetriever()
    results = retriever.retrieve(query, top_k=top_k)
    print("=" * 60)
    print("RAG 检索测试")
    print("=" * 60)
    print(retriever.format_results(query, results))


if __name__ == "__main__":
    run_demo()
