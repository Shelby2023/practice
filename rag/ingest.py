"""构建本地知识库的入库流水线。  建库

这个文件负责完成以下事情：
1. 从配置文件读取知识源路径、Chroma 持久化目录、集合名称和文档 MD5 索引文件路径。
2. 扫描知识源中的多种文档格式，兼容“目录”与“单文件”两种输入。
3. 在处理每个原始文件之前，先计算文件 MD5，并通过独立的索引文件判断该文档是否已入库。
4. 仅对未入库的文档执行 Markdown 转换、标题切分、智能分块和向量化写入。
5. 为每个 chunk 补充 metadata，包括来源路径、文件名、标题、文档类型和 document_md5。
6. 在成功写入后，将文档的文件名、路径、类型、大小和 MD5 记录到索引文件中。
7. 打印本次新增的前 10 条 chunk，便于人工检查切分质量。

当前策略重点：
- PDF 文档优先使用更强的复杂文档解析方案，失败后回退到基础解析方案。
- 对大 PDF 采用 lazy_load() 按页流式读取，减少一次性加载压力。
- 第一版不做图片理解，只保留图片占位或周边文本。
- 公式尽量以文本形式保留，避免直接丢失。
- 当前采用“文档级 MD5 判重”，用于避免重复入库同一份原始文档。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

from my_react_agent_langchain.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIRECTORY,
    DEFAULT_KNOWLEDGE_BASE_DIR,
    DOCUMENT_MD5_INDEX_FILE,
)


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".pptx",
    ".txt",
    ".json",
}

DEFAULT_KNOWLEDGE_BASE_PATH = Path(DEFAULT_KNOWLEDGE_BASE_DIR)
DEFAULT_CHROMA_PERSIST_DIR = Path(CHROMA_PERSIST_DIRECTORY)
DEFAULT_COLLECTION_NAME = CHROMA_COLLECTION_NAME
DEFAULT_MD5_INDEX_FILE = Path(DOCUMENT_MD5_INDEX_FILE)
DEFAULT_CHUNK_SIZE = 300
DEFAULT_CHUNK_OVERLAP = 50

MARKDOWN_HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]


@dataclass
class MarkdownSource:
    """统一承载单个文档转换后的 Markdown 结果。"""

    file_path: Path
    file_name: str
    doc_type: str
    markdown_text: str
    document_md5: str


def scan_knowledge_files(knowledge_base_path: Path) -> List[Path]:
    """扫描知识源路径，兼容目录与单文件两种输入。"""
    if not knowledge_base_path.exists():
        raise FileNotFoundError(f"知识源路径不存在：{knowledge_base_path}")

    if knowledge_base_path.is_file():
        if knowledge_base_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"暂不支持的知识文档格式：{knowledge_base_path.suffix}")
        return [knowledge_base_path]

    file_paths: List[Path] = []
    for path in knowledge_base_path.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if path.name.startswith("~$"):
            continue
        file_paths.append(path)
    return sorted(file_paths)


def detect_document_type(file_path: Path) -> str:
    """根据文件扩展名返回统一的文档类型标识。"""
    suffix = file_path.suffix.lower()
    mapping = {
        ".pdf": "pdf",
        ".docx": "word",
        ".xlsx": "excel",
        ".pptx": "powerpoint",
        ".txt": "txt",
        ".json": "json",
    }
    if suffix not in mapping:
        raise ValueError(f"暂不支持的文档格式：{suffix}")
    return mapping[suffix]


def calculate_file_md5(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """计算原始文件的 MD5，用于文档级去重。"""
    md5 = hashlib.md5()
    with file_path.open("rb") as file:
        while True:
            data = file.read(chunk_size)
            if not data:
                break
            md5.update(data)
    return md5.hexdigest()


def load_md5_index(index_file: Path = DEFAULT_MD5_INDEX_FILE) -> Dict[str, Dict[str, str]]:
    """加载文档 MD5 索引文件，不存在则返回空索引。"""
    if not index_file.exists():
        return {}

    content = index_file.read_text(encoding="utf-8", errors="ignore").strip()
    if not content:
        return {}

    data = json.loads(content)
    return data if isinstance(data, dict) else {}


def save_md5_index(
    index_data: Dict[str, Dict[str, str]],
    index_file: Path = DEFAULT_MD5_INDEX_FILE,
) -> None:
    """持久化保存文档 MD5 索引文件。"""
    index_file.parent.mkdir(parents=True, exist_ok=True)
    index_file.write_text(
        json.dumps(index_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_document_index_record(file_path: Path, document_md5: str) -> Dict[str, str]:
    """构建单个文档的索引记录。"""
    return {
        "file_name": file_path.name,
        "source_path": str(file_path),
        "doc_type": detect_document_type(file_path),
        "file_size": str(file_path.stat().st_size),
        "document_md5": document_md5,
    }


def is_document_already_indexed(
    index_data: Dict[str, Dict[str, str]],
    file_path: Path,
    document_md5: str,
) -> bool:
    """根据独立索引文件判断文档是否已经入库。"""
    record = index_data.get(str(file_path))
    if not record:
        return False
    return record.get("document_md5") == document_md5


def convert_file_to_markdown(file_path: Path) -> MarkdownSource:
    """将单个知识文档转换为统一的 Markdown 文本。"""
    doc_type = detect_document_type(file_path)
    document_md5 = calculate_file_md5(file_path)

    if doc_type == "pdf":
        markdown_text = convert_pdf_to_markdown(file_path)
    elif doc_type == "word":
        markdown_text = convert_word_to_markdown(file_path)
    elif doc_type == "excel":
        markdown_text = convert_excel_to_markdown(file_path)
    elif doc_type == "powerpoint":
        markdown_text = convert_ppt_to_markdown(file_path)
    elif doc_type == "txt":
        markdown_text = convert_txt_to_markdown(file_path)
    elif doc_type == "json":
        markdown_text = convert_json_to_markdown(file_path)
    else:
        raise ValueError(f"未知文档类型：{doc_type}")

    markdown_text = normalize_markdown(markdown_text)

    return MarkdownSource(
        file_path=file_path,
        file_name=file_path.name,
        doc_type=doc_type,
        markdown_text=markdown_text,
        document_md5=document_md5,
    )


def convert_pdf_to_markdown(file_path: Path) -> str:
    """将 PDF 转换为 Markdown。"""
    try:
        return convert_pdf_with_unstructured(file_path)
    except Exception:
        return convert_pdf_with_pypdf(file_path)


def convert_pdf_with_unstructured(file_path: Path) -> str:
    """使用 Unstructured 解析复杂 PDF，并尽量保留结构信息。"""
    from langchain_community.document_loaders import UnstructuredPDFLoader

    loader = UnstructuredPDFLoader(
        str(file_path),
        mode="elements",
        strategy="hi_res",
    )

    markdown_lines: List[str] = [f"# {file_path.stem}", ""]
    documents = loader.load()
    for document in documents:
        category = str(document.metadata.get("category", "")).lower()
        page_number = document.metadata.get("page_number")
        text = (document.page_content or "").strip()

        if not text and "image" in category:
            text = "[图片内容已省略]"

        if not text:
            continue

        if category in {"title", "header"}:
            markdown_lines.append(f"## {text}")
        elif "list" in category:
            markdown_lines.append(f"- {text}")
        elif "table" in category:
            markdown_lines.append(text)
        elif "equation" in category or "formula" in category:
            markdown_lines.append(f"`公式：{text}`")
        else:
            markdown_lines.append(text)

        if page_number is not None:
            markdown_lines.append(f"\n<!-- page: {page_number} -->")
        markdown_lines.append("")

    return "\n".join(markdown_lines)


def convert_pdf_with_pypdf(file_path: Path) -> str:
    """使用 PyPDFLoader 的 lazy_load() 按页流式读取 PDF。"""
    from langchain_community.document_loaders import PyPDFLoader

    loader = PyPDFLoader(str(file_path))
    markdown_pages: List[str] = [f"# {file_path.stem}", ""]

    for index, page in enumerate(loader.lazy_load(), start=1):
        page_text = (page.page_content or "").strip()
        if not page_text:
            continue

        markdown_pages.append(f"## 第 {index} 页")
        markdown_pages.append(page_text)
        markdown_pages.append(f"\n<!-- page: {index} -->")
        markdown_pages.append("")

    return "\n".join(markdown_pages)


def convert_word_to_markdown(file_path: Path) -> str:
    """将 Word 文档转换为 Markdown。"""
    from langchain_community.document_loaders import Docx2txtLoader

    documents = Docx2txtLoader(str(file_path)).load()
    content = "\n\n".join(doc.page_content for doc in documents if doc.page_content)
    return f"# {file_path.stem}\n\n{content}"


def convert_excel_to_markdown(file_path: Path) -> str:
    """将 Excel 文档转换为 Markdown 文本。"""
    import pandas as pd

    markdown_lines: List[str] = [f"# {file_path.stem}", ""]
    excel_file = pd.ExcelFile(file_path)

    for sheet_name in excel_file.sheet_names:
        dataframe = excel_file.parse(sheet_name).fillna("")
        markdown_lines.append(f"## 工作表：{sheet_name}")
        markdown_lines.append(dataframe.to_markdown(index=False))
        markdown_lines.append("")

    return "\n".join(markdown_lines)


def convert_ppt_to_markdown(file_path: Path) -> str:
    """将 PowerPoint 文档转换为 Markdown 文本。"""
    from pptx import Presentation

    presentation = Presentation(str(file_path))
    markdown_lines: List[str] = [f"# {file_path.stem}", ""]

    for slide_index, slide in enumerate(presentation.slides, start=1):
        markdown_lines.append(f"## 第 {slide_index} 页幻灯片")
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                markdown_lines.append(shape.text.strip())
        markdown_lines.append("")

    return "\n".join(markdown_lines)


def convert_txt_to_markdown(file_path: Path) -> str:
    """将 TXT 文档转换为 Markdown 文本。"""
    content = file_path.read_text(encoding="utf-8", errors="ignore")
    return f"# {file_path.stem}\n\n{content}"


def convert_json_to_markdown(file_path: Path) -> str:
    """将 JSON 文档转换为更适合检索的 Markdown 文本。"""
    raw_data = json.loads(file_path.read_text(encoding="utf-8", errors="ignore"))
    formatted_json = json.dumps(raw_data, ensure_ascii=False, indent=2)
    return f"# {file_path.stem}\n\n```json\n{formatted_json}\n```"


def normalize_markdown(markdown_text: str) -> str:
    """对 Markdown 做统一标准化，便于后续按结构切分。"""
    text = markdown_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text.strip()


def split_markdown_by_headers(markdown_text: str) -> List[Document]:
    """基于 Markdown 标题做一级语义切分。"""
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=MARKDOWN_HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    return splitter.split_text(markdown_text)


def estimate_token_count(text: str) -> int:
    """估算中英文混合文本的 token 数量。"""
    english_words = re.findall(r"[A-Za-z0-9_]+", text)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
    punctuation = re.findall(r"[^\w\s\u4e00-\u9fff]", text)

    estimated = (
        math.ceil(len(english_words) * 0.75)
        + len(chinese_chars)
        + math.ceil(len(punctuation) * 0.3)
    )
    return max(1, estimated)


def split_text_preserving_paragraphs(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """在 Markdown 段落边界上做二级智能分块。"""
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    if not paragraphs:
        return []

    chunks: List[str] = []
    current_parts: List[str] = []
    current_token_count = 0

    for paragraph in paragraphs:
        paragraph_tokens = estimate_token_count(paragraph)

        if paragraph_tokens > chunk_size:
            if current_parts:
                chunks.append("\n\n".join(current_parts).strip())
                current_parts = []
                current_token_count = 0

            sentence_chunks = split_oversized_paragraph(paragraph, chunk_size, overlap)
            chunks.extend(sentence_chunks)
            continue

        if current_parts and current_token_count + paragraph_tokens > chunk_size:
            chunks.append("\n\n".join(current_parts).strip())
            current_parts = build_overlap_parts(current_parts, overlap)
            current_token_count = estimate_token_count("\n\n".join(current_parts))

        current_parts.append(paragraph)
        current_token_count += paragraph_tokens

    if current_parts:
        chunks.append("\n\n".join(current_parts).strip())

    return [chunk for chunk in chunks if chunk]


def split_oversized_paragraph(
    paragraph: str,
    chunk_size: int,
    overlap: int,
) -> List[str]:
    """对超长段落按句子继续细分。"""
    sentences = re.split(r"(?<=[。！？.!?])\s+", paragraph)
    sentences = [sentence.strip() for sentence in sentences if sentence.strip()]

    sentence_chunks: List[str] = []
    current_sentences: List[str] = []
    current_token_count = 0

    for sentence in sentences:
        sentence_tokens = estimate_token_count(sentence)

        if current_sentences and current_token_count + sentence_tokens > chunk_size:
            sentence_chunks.append(" ".join(current_sentences).strip())
            current_sentences = build_overlap_parts(current_sentences, overlap)
            current_token_count = estimate_token_count(" ".join(current_sentences))

        current_sentences.append(sentence)
        current_token_count += sentence_tokens

    if current_sentences:
        sentence_chunks.append(" ".join(current_sentences).strip())

    return sentence_chunks


def build_overlap_parts(parts: List[str], overlap: int) -> List[str]:
    """根据 overlap token 目标，保留末尾部分内容作为下一块的上下文。"""
    if not parts:
        return []

    selected: List[str] = []
    token_count = 0

    for part in reversed(parts):
        selected.insert(0, part)
        token_count += estimate_token_count(part)
        if token_count >= overlap:
            break

    return selected


def extract_heading_from_metadata(document: Document) -> str:
    """从一级切分后的 metadata 中提取最贴近的标题文本。"""
    for key in ("h3", "h2", "h1"):
        value = document.metadata.get(key)
        if value:
            return str(value)
    return ""


def chunk_markdown_source(
    source: MarkdownSource,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """将单个 Markdown 文档切分为最终可入库的 Document 列表。"""
    header_sections = split_markdown_by_headers(source.markdown_text)
    final_documents: List[Document] = []
    chunk_index = 0

    for section in header_sections:
        heading = extract_heading_from_metadata(section)
        section_text = section.page_content.strip()
        if not section_text:
            continue

        chunk_texts = split_text_preserving_paragraphs(
            section_text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for chunk_text in chunk_texts:
            metadata = {
                "source_path": str(source.file_path),
                "file_name": source.file_name,
                "chunk_index": chunk_index,
                "heading": heading,
                "doc_type": source.doc_type,
                "document_md5": source.document_md5,
            }
            final_documents.append(
                Document(page_content=chunk_text, metadata=metadata)
            )
            chunk_index += 1

    return final_documents


def build_embedding_model(model_name: str = "qwen3-embedding:4b") -> OllamaEmbeddings:
    """初始化 Ollama embedding 模型。"""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return OllamaEmbeddings(model=model_name, base_url=base_url)


def load_existing_vector_store(
    persist_directory: Path = DEFAULT_CHROMA_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_model: Optional[OllamaEmbeddings] = None,
) -> Chroma:
    """加载已有的 Chroma 向量库，用于后续增量写入。"""
    persist_directory.mkdir(parents=True, exist_ok=True)
    embeddings = embedding_model or build_embedding_model()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
    )


def add_documents_to_vector_store(
    vector_store: Chroma,
    documents: List[Document],
) -> None:
    """向现有 Chroma 向量库增量写入文档。"""
    if not documents:
        return
    vector_store.add_documents(documents)


def process_single_file(
    file_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """完成单个文件从原始文档到最终 chunk 的完整流水线。"""
    markdown_source = convert_file_to_markdown(file_path)
    return chunk_markdown_source(
        markdown_source,
        chunk_size=chunk_size,
        overlap=overlap,
    )


def ingest_documents(
    knowledge_base_path: Path = DEFAULT_KNOWLEDGE_BASE_PATH,
    persist_directory: Path = DEFAULT_CHROMA_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    index_file: Path = DEFAULT_MD5_INDEX_FILE,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> Chroma:
    """执行全量知识库入库流程。"""
    file_paths = scan_knowledge_files(knowledge_base_path)
    all_documents: List[Document] = []
    index_data = load_md5_index(index_file)
    embedding_model = build_embedding_model()
    vector_store = load_existing_vector_store(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_model=embedding_model,
    )

    print(f"开始扫描知识源路径：{knowledge_base_path}")
    print(f"共发现 {len(file_paths)} 个支持的文档文件。")

    for file_path in file_paths:
        try:
            document_md5 = calculate_file_md5(file_path)
            if is_document_already_indexed(index_data, file_path, document_md5):
                print(f"[跳过] {file_path.name} -> 已存在相同 MD5，直接跳过。")
                continue

            documents = process_single_file(
                file_path,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            add_documents_to_vector_store(vector_store, documents)
            all_documents.extend(documents)

            index_data[str(file_path)] = build_document_index_record(
                file_path,
                document_md5,
            )
            save_md5_index(index_data, index_file)

            print(
                f"[成功] {file_path.name} -> 文档类型: {detect_document_type(file_path)}"
                f", chunk 数量: {len(documents)}, document_md5: {document_md5}"
            )
        except Exception as exc:
            print(f"[失败] {file_path.name} -> {exc}")

    print(f"本次新增 chunk 数量：{len(all_documents)}")
    print(
        f"已写入 Chroma。collection={collection_name}, persist_directory={persist_directory}"
    )
    print(f"MD5 索引文件：{index_file}")
    if all_documents:
        print_sample_chunks(all_documents, limit=10, title="前 10 条新增 chunk 预览")
    else:
        print_existing_chunks_from_vector_store(vector_store, limit=10)
    return vector_store


def print_sample_chunks(
    documents: List[Document],
    limit: int = 10,
    title: str = "前 10 条 chunk 预览",
) -> None:
    """将前若干条 chunk 打印到控制台，便于人工检查切分质量。"""
    if not documents:
        print("没有可供预览的新 chunk。")
        return

    preview_count = min(limit, len(documents))
    print("\n" + "=" * 60)
    print(title.replace("10", str(preview_count)))
    print("=" * 60)

    for index, document in enumerate(documents[:preview_count], start=1):
        metadata = document.metadata
        content = document.page_content.strip()
        if len(content) > 300:
            content = content[:300] + "..."

        print(f"chunk {index}")
        print(f"  file_name: {metadata.get('file_name')}")
        print(f"  source_path: {metadata.get('source_path')}")
        print(f"  doc_type: {metadata.get('doc_type')}")
        print(f"  heading: {metadata.get('heading')}")
        print(f"  chunk_index: {metadata.get('chunk_index')}")
        print(f"  document_md5: {metadata.get('document_md5')}")
        print("  content:")
        print(content)
        print("-" * 60)


def print_existing_chunks_from_vector_store(
    vector_store: Chroma,
    limit: int = 10,
) -> None:
    """当本次没有新增 chunk 时，从现有 Chroma 中读取前若干条做预览。"""
    result = vector_store.get(limit=limit, include=["documents", "metadatas"])
    documents = result.get("documents", []) if result else []
    metadatas = result.get("metadatas", []) if result else []

    if not documents:
        print("知识库中当前没有可供预览的 chunk。")
        return

    preview_documents = [
        Document(page_content=doc or "", metadata=metadata or {})
        for doc, metadata in zip(documents, metadatas)
    ]
    print_sample_chunks(
        preview_documents,
        limit=limit,
        title="前 10 条已存在 chunk 预览",
    )


if __name__ == "__main__":
    ingest_documents()
